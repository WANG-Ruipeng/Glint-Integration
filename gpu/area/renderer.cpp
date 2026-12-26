#include "../device.inc"

struct SquareGpu : Gpu {
    ComPtr<ID3D12Resource> partial;

    SquareGpu() : Gpu(".", 800 * 800, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}) {
        initCompact();
        partial = buffer(1024 * 128 * 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    }

    // Dispatch an entire row of Table 1. Only GPU work between queries is timed.
    double render(Settings s, unsigned detector, const std::array<ComPtr<ID3D12Resource>, 5> &inputs,
                  std::vector<Float4> *image) {
        begin();
        list->SetComputeRootSignature(root.Get());
        list->SetComputeRoot32BitConstants(0, sizeof(s) / 4, &s, 0);
        for (unsigned i = 0; i < inputs.size(); ++i)
            list->SetComputeRootShaderResourceView(i < 2 ? 1 + i : 2 + i,
                                                   inputs[i]->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(3, pixels->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(9, active->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(10, arguments->GetGPUVirtualAddress());

        auto dispatch = [&](unsigned id, unsigned size) {
            list->SetPipelineState(pipelines.at(id).Get());
            list->Dispatch(size, size, 1);
            computeBarrier();
        };
        auto indirect = [&](unsigned id, unsigned offset) {
            list->SetPipelineState(pipelines.at(id).Get());
            list->ExecuteIndirect(indirectSignature.Get(), 1, arguments.Get(), offset, nullptr, 0);
            computeBarrier();
        };
        constexpr auto rw = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        constexpr auto args = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
        constexpr auto src = D3D12_RESOURCE_STATE_COPY_SOURCE;
        list->EndQuery(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        dispatch(0, 1);                     // reset active list
        dispatch(s.mode == 6 ? 2 : 3, 100); // light-contour or cone cull
        dispatch(1, 1);                     // indirect arguments
        transition(arguments.Get(), rw, args);
        indirect(s.mode, 0);
        transition(arguments.Get(), args, rw);
        if (detector) {
            dispatch(0, 1);
            dispatch(detector, 100); // competing pixels or all peaks
            dispatch(9, 1);
            transition(arguments.Get(), rw, args);
            list->SetComputeRoot32BitConstant(0, 16, 4);
            list->SetComputeRootUnorderedAccessView(10, partial->GetGPUVirtualAddress());
            indirect(10, 0);  // 128 groups per selected pixel
            indirect(11, 12); // reduce the partial sums
            transition(arguments.Get(), args, rw);
        }
        list->EndQuery(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        list->ResolveQueryData(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, timestampReadback.Get(),
                               0);
        if (detector) {
            transition(active.Get(), rw, src);
            list->CopyBufferRegion(countReadback.Get(), 0, active.Get(), 0, 4);
            transition(active.Get(), src, rw);
        }
        if (image) {
            transition(pixels.Get(), rw, src);
            list->CopyResource(readback.Get(), pixels.Get());
            transition(pixels.Get(), src, rw);
        }
        submit();
        D3D12_RANGE range{0, 16}, none{0, 0};
        void *data = nullptr;
        check(timestampReadback->Map(0, &range, &data), "Map timestamps");
        auto ticks = static_cast<const uint64_t *>(data);
        double ms = 1000. * double(ticks[1] - ticks[0]) / double(frequency);
        timestampReadback->Unmap(0, &none);
        if (detector) {
            range.End = 4;
            check(countReadback->Map(0, &range, &data), "Read queue size");
            auto count = *static_cast<const uint32_t *>(data);
            countReadback->Unmap(0, &none);
            if (count > 1024) throw std::runtime_error("Refinement queue exceeds 1024 slots");
        }
        if (image) {
            range.End = pixelCount * sizeof(Float4);
            check(readback->Map(0, &range, &data), "Read rendered image");
            auto begin = static_cast<const Float4 *>(data);
            image->assign(begin, begin + pixelCount);
            readback->Unmap(0, &none);
        }
        return ms;
    }
};

int wmain(int argc, wchar_t **argv) try {
    if (argc != 6) throw std::runtime_error("Usage: renderer converted first last batches reference");
    fs::path material = argv[1];
    int first = std::stoi(argv[2]), last = std::stoi(argv[3]);
    int batches = std::stoi(argv[4]);
    bool reference = std::stoi(argv[5]) == 1;
    SquareGpu gpu;
    std::wcout << gpu.adapter << std::endl;
    auto bounds = bytes(material / "bound2");
    if (bounds.size() != 22369540 || fs::file_size(material / "normal") != 8388608)
        throw std::runtime_error("Invalid square scene input sizes");
    bounds.erase(bounds.begin(), bounds.begin() + 4);
    std::array<ComPtr<ID3D12Resource>, 5> inputs = {gpu.upload(bytes(material / "normal")), nullptr,
                                                    gpu.upload(bounds), gpu.upload(bytes("offsets.bin")),
                                                    gpu.upload(bytes("ids.bin"))};
    const double dist = std::sqrt(1. + 1.75 * 1.75);
    const double omega = 2 * 3.141592653589793 * (1 - std::sqrt(1 - .025 * .025 / (dist * dist)));
    const double tg = std::tan(omega / 4);
    const float half = float(dist * std::sqrt(tg * tg + tg * std::sqrt(1 + tg * tg))) * 2;
    struct Pass {
        const char *name;
        unsigned id, detector;
    };
    const Pass rows[] = {{"raw4", 4, 0}, {"fixed4", 5, 0}, {"fixed6", 6, 0},
                         {"ties", 6, 7}, {"peaks", 6, 8},  {"reference", 12, 0}};
    for (int frame = first; frame <= last; ++frame) {
        fs::path out = std::to_string(frame);
        auto geometry = out / "geometry.bin";
        if (fs::file_size(geometry) != 51200000) throw std::runtime_error("Invalid G-buffer size");
        inputs[1] = gpu.upload(bytes(geometry));
        std::ofstream log(out / "times.csv");
        log << "method,batch,gpu_ms\n" << std::setprecision(10);
        for (int batch = -1; batch < batches; ++batch) {
            for (auto pass : rows) {
                if (pass.id == 12 && (!reference || batch != -1)) continue;
                std::vector<Float4> image;
                Settings s{800, 800, 1024, pass.id, pass.id == 12 ? 64u : 0u, 0, 3, 190817, half, 0};
                auto elapsed = gpu.render(s, pass.detector, inputs, batch == -1 ? &image : nullptr);
                log << pass.name << ',' << batch << ',' << elapsed << '\n';
                if (batch == -1) {
                    std::ofstream raw(out / (std::string(pass.name) + ".rgba"), std::ios::binary);
                    if (!raw.write(reinterpret_cast<char *>(image.data()), image.size() * sizeof(Float4)))
                        throw std::runtime_error("Failed to save rendered image");
                }
            }
        }
        std::cout << "Rendered frame " << frame << std::endl;
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
