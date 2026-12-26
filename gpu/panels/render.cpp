// Static teapot under a four-by-four array of contiguous square panels.
// Each method owns its guide history and reservoirs. Pass zero has no donor history.
#include "../device.inc"
#include <Rtxdi/RtxdiParameters.h>
#include <random>

using Resource = ComPtr<ID3D12Resource>;
constexpr auto Read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto Write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr auto Indirect = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
constexpr unsigned Side = 384, Count = Side * Side;
constexpr size_t GuideBytes = Count * 16 * sizeof(Float4);

struct History {
    Resource reservoirs, guide;
    History(Gpu& g) {
        constexpr unsigned Block = RTXDI_RESERVOIR_BLOCK_SIZE;
        static_assert(Side % Block == 0);
        // Two temporary layers and two persistent layers alternating by pass.
        reservoirs = g.buffer(4 * Count * sizeof(RTXDI_PackedDIReservoir),
                              D3D12_HEAP_TYPE_DEFAULT, Write, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        guide = g.buffer(2 * GuideBytes, D3D12_HEAP_TYPE_DEFAULT, Write,
                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    }
};

struct Renderer {
    Gpu g;
    Resource normals, bounds, surface, camera, draws, scratch;
    History point, panel;
    unsigned waves;

    Renderer(fs::path work, fs::path converted)
        : g(work, Count, {0,1,2,3,4,5,6,7,8,9,10,11}), point(g), panel(g) {
        auto b = bytes(converted / "bound2");
        auto n = bytes(converted / "normal");
        auto gb = bytes(work / "gbuffer.bin");
        auto cam = bytes(work / "camera.bin");
        if (b.size()!=22369540 || n.size()!=8388608 ||
            gb.size()!=Count*5*sizeof(Float4) || cam.size()!=8*sizeof(Float4))
            throw std::runtime_error("Invalid panel input dimensions");
        b.erase(b.begin(), b.begin()+4);
        bounds = g.upload(b);
        normals = g.upload(n);
        surface = g.upload(gb);
        camera = g.upload(cam);
        draws = g.buffer(Count * sizeof(Float4), D3D12_HEAP_TYPE_DEFAULT, Write,
                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        scratch = g.buffer(Count * sizeof(Float4), D3D12_HEAP_TYPE_DEFAULT, Write,
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        g.initCompact();
        D3D12_FEATURE_DATA_D3D12_OPTIONS1 p{};
        check(g.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &p, sizeof(p)), "Wave size");
        waves = p.TotalLaneCount / p.WaveLaneCountMin;
        std::wcout << g.adapter << ", " << waves << " resident waves" << std::endl;
    }

    void srv(unsigned i, const Resource& r) {
        g.list->SetComputeRootShaderResourceView(i < 2 ? i+1 : i+2, r->GetGPUVirtualAddress());
    }
    void uav(unsigned i, const Resource& r, size_t offset=0) {
        g.list->SetComputeRootUnorderedAccessView(i ? 8+i : 3, r->GetGPUVirtualAddress()+offset);
    }
    void begin(const Settings& s) {
        g.begin();
        g.list->SetComputeRootSignature(g.root.Get());
        g.list->SetComputeRoot32BitConstants(0, sizeof(s)/4, &s, 0);
        srv(0, normals);
        srv(1, surface);
        srv(2, bounds);
    }
    void dispatch(unsigned slot, unsigned x=Side/8, unsigned y=Side/8) {
        g.list->SetPipelineState(g.pipelines.at(slot).Get());
        g.list->Dispatch(x, y, 1);
        g.computeBarrier();
    }
    void indirect(unsigned slot, unsigned offset) {
        g.list->SetPipelineState(g.pipelines.at(slot).Get());
        g.list->ExecuteIndirect(g.indirectSignature.Get(), 1, g.arguments.Get(), offset, nullptr, 0);
        g.computeBarrier();
    }
    void submit(const fs::path& output) {
        if (output.empty()) { g.submit(); return; }
        g.transition(g.pixels.Get(), Write, D3D12_RESOURCE_STATE_COPY_SOURCE);
        g.list->CopyResource(g.readback.Get(), g.pixels.Get());
        g.transition(g.pixels.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, Write);
        g.submit();
        D3D12_RANGE range{0, Count*sizeof(Float4)}, none{0,0};
        void* p;
        check(g.readback->Map(0, &range, &p), "Image readback");
        std::ofstream file(output, std::ios::binary);
        file.write(static_cast<const char*>(p), range.End);
        g.readback->Unmap(0, &none);
        if (!file) throw std::runtime_error("Cannot write radiance");
    }

    void reference(const fs::path& work) {
        // Evaluate the unsplit square independently, 128 segments per edge.
        for (unsigned y=0; y<Side; y+=4) {
            Settings s{Side,4,1024,0,128,0,0,10781,.18f,0};
            s.geometry = y;
            begin(s);
            uav(0, g.pixels);
            dispatch(0, Side, 4);
            submit(y+4 == Side ? work / "reference.rgba" : fs::path{});
        }
    }

    double render(bool panels, unsigned pass, unsigned seed, const fs::path& output) {
        History& h = panels ? panel : point;
        Settings s{Side,Side,1024,pass,2048,16,unsigned(pass > 0),seed + pass*19349663u,
                   .045f, panels ? float(waves) : .15f};
        s.tileSize = panels ? 1307 : 0;
        begin(s);
        g.list->EndQuery(g.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        uav(0, h.guide, (pass % 2) * GuideBytes);
        if (panels) {
            uav(1, g.active);
            uav(2, g.pixels);
            dispatch(6,1,1); // Reset the work queue.
            dispatch(7);     // Cull and append contributing pixels.
            uav(2, g.arguments);
            dispatch(8,1,1);
            g.transition(g.active.Get(), Write, Read);
            g.transition(g.arguments.Get(), Write, Indirect);
            srv(5, g.active);
            uav(1, draws);
            indirect(9,0);   // Integrate and draw from the per-panel RGB table.
        } else {
            uav(1, draws);
            uav(2, scratch);
            dispatch(1, Side, Side);
        }
        g.transition(draws.Get(), Write, Read);
        g.transition(h.guide.Get(), Write, Read);
        srv(3, h.guide);
        srv(4, draws);
        srv(5, surface);
        srv(6, camera);
        uav(0, g.pixels);
        uav(1, h.reservoirs);
        if (panels) {
            srv(2, g.active);
            indirect(10,12); // Initial + temporal reuse.
            indirect(11,12); // Spatial reuse + receiver transport + shading.
            g.transition(g.active.Get(), Read, Write);
            g.transition(g.arguments.Get(), Indirect, Write);
        } else {
            dispatch(2);
            dispatch(3);
            uav(0, scratch);
            dispatch(4);
            uav(0, g.pixels);
            dispatch(5);
        }
        g.transition(draws.Get(), Read, Write);
        g.transition(h.guide.Get(), Read, Write);
        g.list->EndQuery(g.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        g.list->ResolveQueryData(g.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2,
                                 g.timestampReadback.Get(), 0);
        submit(output);
        D3D12_RANGE range{0,16}, none{0,0};
        void* p;
        check(g.timestampReadback->Map(0,&range,&p), "Timestamps");
        auto ticks = static_cast<UINT64*>(p);
        double ms = (ticks[1]-ticks[0]) * 1000. / g.frequency;
        g.timestampReadback->Unmap(0,&none);
        return ms;
    }
};

int wmain(int argc, wchar_t** argv) try {
    if (argc < 5) throw std::runtime_error("render WORK CONVERTED PASSES SEED...");
    const fs::path work = argv[1];
    const unsigned passes = std::stoul(argv[3]);
    if (passes < 1 || passes > 4) throw std::runtime_error("Expected 1 to 4 passes");
    Renderer r(work, argv[2]);
    r.reference(work);
    std::ofstream log(work/"times.csv");
    log << "seed,pass,batch,method,gpu_ms\n" << std::setprecision(12);
    for (int i=4; i<argc; ++i) {
        unsigned seed = std::stoul(argv[i]);
        std::mt19937 rng(seed);
        std::array<bool,2> order{false,true};
        for (unsigned pass=0; pass<passes; ++pass) {
            for (int batch=-1; batch<5; ++batch) {
                std::shuffle(order.begin(), order.end(), rng);
                for (bool panels : order) {
                    std::string method = panels ? "panel" : "point";
                    auto file = std::to_string(seed)+"-"+method+"-"+std::to_string(pass)+".rgba";
                    double ms = r.render(panels, pass, seed, batch==-1 ? work/file : fs::path{});
                    log << seed << ',' << pass << ',' << batch << ',' << method << ',' << ms << '\n';
                }
            }
        }
    }
    if (!log) throw std::runtime_error("Cannot write time log");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
