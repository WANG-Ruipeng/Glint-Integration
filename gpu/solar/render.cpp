// Figure 18. Both estimators share the exact same fresh sky proposals.
#include "../device.inc"

namespace {
using Resource = ComPtr<ID3D12Resource>;
constexpr auto SRV = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto UAV = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr unsigned Width = 800, Pixels = Width*Width, Seed = 215227;
constexpr float Angle = 150*3.14159265359f/180;

void uploadTexture(Gpu& gpu,const std::vector<unsigned char>& src){
    const UINT* shape=reinterpret_cast<const UINT*>(src.data());
    UINT width=shape[0],height=shape[1];const float* rgb=reinterpret_cast<const float*>(src.data()+8);
    D3D12_HEAP_PROPERTIES props{};props.Type=D3D12_HEAP_TYPE_DEFAULT;props.CreationNodeMask=props.VisibleNodeMask=1;
    D3D12_RESOURCE_DESC desc{};desc.Dimension=D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Format=DXGI_FORMAT_R32G32B32A32_FLOAT;desc.Width=width;desc.Height=height;desc.DepthOrArraySize=1;desc.MipLevels=1;desc.SampleDesc.Count=1;
    check(gpu.device->CreateCommittedResource(&props,D3D12_HEAP_FLAG_NONE,&desc,D3D12_RESOURCE_STATE_COPY_DEST,nullptr,IID_PPV_ARGS(&gpu.cubeTex)),"create HDR texture");
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};UINT64 total;
    gpu.device->GetCopyableFootprints(&desc,0,1,0,&fp,nullptr,nullptr,&total);
    auto staging=gpu.buffer(total,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);
    D3D12_RANGE empty{0,0};void* ptr;check(staging->Map(0,&empty,&ptr),"map HDR staging");
    for(unsigned y=0;y<height;y++){float* row=reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(ptr)+fp.Offset+y*fp.Footprint.RowPitch);
        for(unsigned x=0;x<width;x++){for(unsigned c=0;c<3;c++)row[4*x+c]=rgb[3*(y*width+x)+c];row[4*x+3]=1;}}
    staging->Unmap(0,nullptr);gpu.begin();D3D12_TEXTURE_COPY_LOCATION dst{},from{};
    dst.pResource=gpu.cubeTex.Get();dst.Type=D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    from.pResource=staging.Get();from.Type=D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;from.PlacedFootprint=fp;
    gpu.list->CopyTextureRegion(&dst,0,0,0,&from,nullptr);gpu.transition(gpu.cubeTex.Get(),D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);gpu.submit();
    D3D12_DESCRIPTOR_HEAP_DESC hp{};hp.Type=D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;hp.NumDescriptors=2;hp.Flags=D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    check(gpu.device->CreateDescriptorHeap(&hp,IID_PPV_ARGS(&gpu.texHeap)),"create HDR SRV heap");
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};srv.Format=desc.Format;srv.Shader4ComponentMapping=D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.ViewDimension=D3D12_SRV_DIMENSION_TEXTURE2D;srv.Texture2D.MipLevels=1;
    gpu.device->CreateShaderResourceView(gpu.cubeTex.Get(),&srv,gpu.texHeap->GetCPUDescriptorHandleForHeapStart());
}

struct Renderer {
    Gpu gpu;
    Resource normals, bounds, chart, quantiles, frame;
    Resource proposals[2], means[2], core;

    Resource buffer(size_t count) {
        return gpu.buffer(count*sizeof(Float4), D3D12_HEAP_TYPE_DEFAULT, UAV,
                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    }

    Renderer(const fs::path &work, const fs::path &assets)
        : gpu(work, Pixels, {1, 2, 3, 4, 5}) {
        normals = gpu.upload(bytes(assets / "converted/normal"));
        auto boxes = bytes(assets / "converted/bound2");
        boxes.erase(boxes.begin(), boxes.begin()+4);
        bounds = gpu.upload(boxes);
        chart = gpu.upload(bytes(work/"chart.bin"));
        quantiles = gpu.upload(bytes(work/"quantiles.bin"));
        frame = gpu.upload(bytes(work/"frame.bin"));
        uploadTexture(gpu, bytes(work/"background.rgb"));
        for (unsigned i=0; i<2; ++i) {
            proposals[i] = buffer(2*Pixels);
            means[i] = buffer(Pixels);
        }
        core = buffer(Pixels);
    }

    void srv(unsigned slot, const Resource &r) {
        gpu.list->SetComputeRootShaderResourceView(slot<2 ? slot+1 : slot+2, r->GetGPUVirtualAddress());
    }
    void uav(unsigned slot, const Resource &r) {
        gpu.list->SetComputeRootUnorderedAccessView(slot ? slot+8 : 3, r->GetGPUVirtualAddress());
    }
    void begin(const Resource &geometry, const Resource &light) {
        gpu.begin();
        gpu.list->SetComputeRootSignature(gpu.root.Get());
        ID3D12DescriptorHeap *heaps[]{gpu.texHeap.Get()};
        gpu.list->SetDescriptorHeaps(1, heaps);
        gpu.list->SetComputeRootDescriptorTable(11, gpu.texHeap->GetGPUDescriptorHandleForHeapStart());
        srv(0, normals); srv(1, geometry); srv(2, bounds); srv(4, light); srv(6, quantiles);
    }
    void dispatch(unsigned shader, const Settings &s) {
        gpu.list->SetComputeRoot32BitConstants(0, sizeof(Settings)/4, &s, 0);
        gpu.list->SetPipelineState(gpu.pipelines.at(shader).Get());
        gpu.list->Dispatch(s.width, s.height, 1);
    }
    void download(const Resource &r, std::vector<Float4> &data) {
        gpu.begin();
        gpu.transition(r.Get(), UAV, D3D12_RESOURCE_STATE_COPY_SOURCE);
        const size_t size = sizeof(Float4)*data.size();
        gpu.list->CopyBufferRegion(gpu.readback.Get(), 0, r.Get(), 0, size);
        gpu.transition(r.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, UAV);
        gpu.submit();
        D3D12_RANGE range{0, size}, empty{0, 0};
        void *ptr = nullptr;
        check(gpu.readback->Map(0, &range, &ptr), "Image readback");
        std::memcpy(data.data(), ptr, size);
        gpu.readback->Unmap(0, &empty);
    }
    void write(const fs::path &file, const std::vector<Float4> &data) {
        std::ofstream f(file, std::ios::binary);
        f.write(reinterpret_cast<const char*>(data.data()), data.size()*sizeof(Float4));
        f.close();
        if (!f) throw std::runtime_error("Failed to write image");
    }

    double pass(unsigned index, bool point) {
        unsigned now=index%2, old=1-now;
        Settings s{Width, Width, 1024, 0, 0, 1024, 512, Seed+index*19349663u, Angle,
                   1, .01f, float(index), point ? 32u : 0u, 0};
        begin(frame, chart);
        gpu.list->EndQuery(gpu.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        if (!point) {
            uav(0, core);
            dispatch(1, s);
            gpu.computeBarrier();
        }
        s.budget = 256;
        uav(0, proposals[now]); uav(1, core);
        dispatch(point ? 2 : 3, s);
        gpu.computeBarrier();
        for (auto &p : proposals) gpu.transition(p.Get(), UAV, SRV);
        srv(3, proposals[now]); srv(5, proposals[old]);
        uav(0, means[now]); uav(2, means[old]);
        dispatch(4, s);
        gpu.computeBarrier();
        for (auto &p : proposals) gpu.transition(p.Get(), SRV, UAV);
        gpu.list->EndQuery(gpu.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        gpu.list->ResolveQueryData(gpu.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2,
                                   gpu.timestampReadback.Get(), 0);
        gpu.submit();
        D3D12_RANGE range{0,16}, empty{0,0};
        void *ptr = nullptr;
        check(gpu.timestampReadback->Map(0, &range, &ptr), "GPU timestamps");
        auto ticks = static_cast<UINT64*>(ptr);
        double ms = (ticks[1]-ticks[0])*1000./gpu.frequency;
        gpu.timestampReadback->Unmap(0, &empty);
        return ms;
    }

    void reference(const fs::path &work) {
        constexpr unsigned side=64, groups=64, samples=65536;
        auto hdr = gpu.upload(bytes(work/"full.bin"));
        std::vector<Float4> image(side*side);
        for (std::string window : {"A", "B"}) {
            auto geometry = gpu.upload(bytes(work/(window+".bin")));
            for (unsigned half=0; half<2; ++half) {
                std::vector<std::array<double,3>> sum(side*side);
                for (unsigned j=0; j<groups; ++j) {
                    Settings s{side, side, 1024, 0, samples, 1024, 512,
                               810013+half*185497u+j*371237u, Angle, 1};
                    begin(geometry, hdr);
                    uav(0, gpu.pixels);
                    dispatch(5, s);
                    gpu.submit();
                    download(gpu.pixels, image);
                    for (unsigned i=0; i<image.size(); ++i) {
                        sum[i][0]+=image[i].x; sum[i][1]+=image[i].y; sum[i][2]+=image[i].z;
                    }
                }
                for (unsigned i=0; i<image.size(); ++i) {
                    auto &v = sum[i];
                    image[i] = {float(v[0]/groups), float(v[1]/groups), float(v[2]/groups), 0};
                }
                write(work/(window+std::to_string(half)+".bin"), image);
            }
        }
    }
};
} // namespace

int wmain(int argc, wchar_t** argv) try {
    if (argc!=4) throw std::runtime_error("Expected work, assets and reference flag");
    fs::path work=argv[1];
    Renderer renderer(work, argv[2]);
    std::wcout << renderer.gpu.adapter << std::endl;
    std::vector<Float4> image(Pixels);
    std::ofstream times(work/"times.csv");
    times << "method,batch,pass0_ms,pass1_ms,pass2_ms,pass3_ms,total_ms\n";
    // Begin every batch with empty history, and alternate method order.
    for (int batch=-1; batch<5; ++batch) for (int r=0; r<2; ++r) {
        bool point = (r+batch+1)%2==0;
        std::string method = point ? "point32" : "cells";
        times << method << ',' << batch;
        double total=0;
        for (unsigned pass=0; pass<4; ++pass) {
            double ms = renderer.pass(pass, point);
            times << ',' << ms;
            total += ms;
        }
        times << ',' << total << '\n';
        if (batch==4) {
            renderer.download(renderer.means[1], image);
            renderer.write(work/(method+".bin"), image);
        }
    }
    if (!times) throw std::runtime_error("Failed to write GPU times");
    if (std::stoi(argv[3])) renderer.reference(work);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
