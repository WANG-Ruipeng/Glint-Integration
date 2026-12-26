// The environment, material and receiver records are built before timing.
#include "../device.inc"

void uploadSharedCube(Gpu& gpu,const std::vector<unsigned char>& src){
    if(src.size()<16)throw std::runtime_error("Missing cube header");
    const auto* dims=reinterpret_cast<const unsigned*>(src.data());
    unsigned n=dims[0],levels=dims[1],count=6*levels;
    if(n!=512||levels!=10||dims[2]!=6||dims[3]!=3)throw std::runtime_error("Invalid mip cube header");
    D3D12_RESOURCE_DESC desc{};desc.Dimension=D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Format=DXGI_FORMAT_R9G9B9E5_SHAREDEXP;desc.SampleDesc.Count=1;desc.Width=desc.Height=n;desc.DepthOrArraySize=6;desc.MipLevels=static_cast<UINT16>(levels);
    D3D12_HEAP_PROPERTIES props{};props.Type=D3D12_HEAP_TYPE_DEFAULT;props.CreationNodeMask=props.VisibleNodeMask=1;
    check(gpu.device->CreateCommittedResource(&props,D3D12_HEAP_FLAG_NONE,&desc,D3D12_RESOURCE_STATE_COPY_DEST,nullptr,IID_PPV_ARGS(&gpu.cubeTex)),"create mip cube");
    std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fp(count);UINT64 total;
    gpu.device->GetCopyableFootprints(&desc,0,count,0,fp.data(),nullptr,nullptr,&total);
    auto stage=gpu.buffer(total,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);
    D3D12_RANGE empty{0,0};void* mapped;check(stage->Map(0,&empty,&mapped),"map mip cube");
    size_t pos=16;
    for(unsigned level=0;level<levels;level++){
        unsigned w=n>>level;
        for(unsigned face=0;face<6;face++)for(unsigned y=0;y<w;y++){
            auto& faceFp=fp[face*levels+level];
            if(pos+4*w>src.size())throw std::runtime_error("Incomplete mip cube");
            memcpy(static_cast<unsigned char*>(mapped)+faceFp.Offset+y*faceFp.Footprint.RowPitch,src.data()+pos,4*w);
            pos+=4*w;
        }
    }
    if(pos!=src.size())throw std::runtime_error("Unexpected trailing mip cube data");
    stage->Unmap(0,nullptr);gpu.begin();
    for(unsigned i=0;i<count;i++){
        D3D12_TEXTURE_COPY_LOCATION to{},from{};to.pResource=gpu.cubeTex.Get();to.SubresourceIndex=i;
        from.pResource=stage.Get();from.Type=D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;from.PlacedFootprint=fp[i];
        gpu.list->CopyTextureRegion(&to,0,0,0,&from,nullptr);
    }
    gpu.transition(gpu.cubeTex.Get(),D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);gpu.submit();
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};srv.Format=desc.Format;srv.Shader4ComponentMapping=D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.ViewDimension=D3D12_SRV_DIMENSION_TEXTURECUBE;srv.TextureCube.MipLevels=levels;
    auto handle=gpu.texHeap->GetCPUDescriptorHandleForHeapStart();handle.ptr+=gpu.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    gpu.device->CreateShaderResourceView(gpu.cubeTex.Get(),&srv,handle);
}

void makeHeap(Gpu& gpu) {
    D3D12_DESCRIPTOR_HEAP_DESC hp{};
    hp.Type=D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;hp.NumDescriptors=2;hp.Flags=D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    gpu.texHeap.Reset();
    check(gpu.device->CreateDescriptorHeap(&hp,IID_PPV_ARGS(&gpu.texHeap)),"sky descriptors");
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format=DXGI_FORMAT_R32G32B32A32_FLOAT;srv.Shader4ComponentMapping=D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.ViewDimension=D3D12_SRV_DIMENSION_TEXTURE2D;srv.Texture2D.MipLevels=1;
    gpu.device->CreateShaderResourceView(nullptr,&srv,gpu.texHeap->GetCPUDescriptorHandleForHeapStart());
}

void save(Gpu& gpu, const fs::path& path) {
    const size_t size=gpu.pixelCount*sizeof(Float4);
    gpu.begin();
    gpu.transition(gpu.pixels.Get(),D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE);
    gpu.list->CopyResource(gpu.readback.Get(),gpu.pixels.Get());
    gpu.transition(gpu.pixels.Get(),D3D12_RESOURCE_STATE_COPY_SOURCE,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    gpu.submit();
    void* ptr=nullptr;
    D3D12_RANGE read{0,size}, none{0,0};
    check(gpu.readback->Map(0,&read,&ptr),"read output");
    std::ofstream out(path,std::ios::binary);
    out.write(static_cast<const char*>(ptr),size);
    gpu.readback->Unmap(0,&none);
    if(!out)throw std::runtime_error("Cannot save linear output");
}

int wmain(int argc, wchar_t** argv) try {
    if(argc!=5)throw std::runtime_error("Expected work directory, Wu normals, angle and reference flag");
    const fs::path w=argv[1];
    const int degrees=std::stoi(argv[3]);
    const bool reference=std::stoi(argv[4])!=0;
    constexpr unsigned size=800;
    Gpu gpu(w,size*size,{0,1,2,3});
    std::wcout<<gpu.adapter<<L"\n";
    gpu.initCompact();
    makeHeap(gpu);
    uploadSharedCube(gpu,bytes(w/"cube9.bin"));
    auto upload=[&](const fs::path& p,size_t size){
        auto data=bytes(p);
        if (data.size()!=size) throw std::runtime_error("Wrong input size: "+p.string());
        return gpu.upload(data);
    };
    auto normal=upload(w/"normal.bin",4194304);
    auto atlas=upload(w/"material.bin",33721856);
    auto gb=upload(w/"frame.bin",size*size*80);
    auto& list=gpu.list;
    Settings s{size,size,1024,2,0,1024,512,71481,degrees*3.14159265359f/180,2.05f,1,0,128,0};
    auto begin=[&](){
        gpu.begin();
        list->SetComputeRootSignature(gpu.root.Get());
        list->SetComputeRoot32BitConstants(0,sizeof(s)/4,&s,0);
        list->SetComputeRootShaderResourceView(2,gb->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(3,gpu.pixels->GetGPUVirtualAddress());
    };
    // Include foreground compaction and the indirect dispatch, exclude transfers.
    std::ofstream timings(w/"timing.csv");
    timings<<"batch,gpu_ms\n";
    for(int batch=-2;batch<5;batch++){
        begin();
        ID3D12DescriptorHeap* heaps[]={gpu.texHeap.Get()};
        list->SetDescriptorHeaps(1,heaps);
        list->SetComputeRootDescriptorTable(11,gpu.texHeap->GetGPUDescriptorHandleForHeapStart());
        list->SetComputeRootShaderResourceView(4,atlas->GetGPUVirtualAddress());
        list->SetComputeRootShaderResourceView(5,normal->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(9,gpu.active->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(10,gpu.arguments->GetGPUVirtualAddress());
        list->EndQuery(gpu.timestamps.Get(),D3D12_QUERY_TYPE_TIMESTAMP,0);
        list->SetPipelineState(gpu.pipelines[0].Get());
        list->Dispatch(1,1,1);
        gpu.computeBarrier();
        list->SetPipelineState(gpu.pipelines[1].Get());
        list->Dispatch(size*size/128,1,1);
        gpu.computeBarrier();
        gpu.transition(gpu.arguments.Get(),D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
        list->SetPipelineState(gpu.pipelines[2].Get());
        list->ExecuteIndirect(gpu.indirectSignature.Get(),1,gpu.arguments.Get(),0,nullptr,0);
        gpu.transition(gpu.arguments.Get(),D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        gpu.computeBarrier();
        list->EndQuery(gpu.timestamps.Get(),D3D12_QUERY_TYPE_TIMESTAMP,1);
        list->ResolveQueryData(gpu.timestamps.Get(),D3D12_QUERY_TYPE_TIMESTAMP,0,2,gpu.timestampReadback.Get(),0);
        gpu.submit();
        void* ptr=nullptr;
        D3D12_RANGE read{0,16}, none{0,0};
        check(gpu.timestampReadback->Map(0,&read,&ptr),"read timestamps");
        auto t=static_cast<uint64_t*>(ptr);
        timings<<batch<<","<<std::setprecision(12)<<1000.*(t[1]-t[0])/gpu.frequency<<"\n";
        gpu.timestampReadback->Unmap(0,&none);
    }
    save(gpu,w/"mixed.rgba");
    if(reference){
        auto full=upload(argv[2],1024*1024*8);
        auto sky=upload(w/"panorama.rgba",1024*512*16);
        auto quantiles=upload(w/"quantiles.bin",65537*4);
        s.budget=65536;
        s.viewShift=1;
        for(unsigned seed:{591567u,994317u}){
            s.seed=seed;
            // Short command lists avoid a single long-running reference dispatch.
            for(unsigned y=0;y<size;y+=48){
                s.height=std::min(48u,size-y);
                s.geometry=y;
                begin();
                list->SetPipelineState(gpu.pipelines[3].Get());
                list->SetComputeRootShaderResourceView(1,full->GetGPUVirtualAddress());
                list->SetComputeRootShaderResourceView(6,sky->GetGPUVirtualAddress());
                list->SetComputeRootShaderResourceView(8,quantiles->GetGPUVirtualAddress());
                list->Dispatch(size,s.height,1);
                gpu.computeBarrier();
                gpu.submit();
            }
            save(gpu,w/(seed==591567?"refA.rgba":"refB.rgba"));
        }
    }
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
