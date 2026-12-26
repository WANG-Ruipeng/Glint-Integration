#pragma once
#define NOMINMAX
#include <windows.h>
#include <wrl/client.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wincodec.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

struct Float2 { float x, y; };
struct Float4 { float x, y, z, w; };
struct Uint2 { uint32_t x, y; };
struct Settings {
    uint32_t width, height, mapSize, mode;
    uint32_t budget, footprint, smallLight, seed;
    float lightShift, viewShift;
    float uvShift = 0, cameraYaw = 0;
    uint32_t tileSize = 0, geometry = 0;
};
void check(HRESULT result, const char* operation)
{
    if (FAILED(result)) {
        char error[100]{};
        sprintf_s(error, "%s: HRESULT 0x%08lX", operation, static_cast<unsigned long>(result));
        throw std::runtime_error(error);
    }
}

struct Gpu {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12QueryHeap> timestamps;
    ComPtr<ID3D12RootSignature> root; ComPtr<ID3D12Resource> cubeTex; ComPtr<ID3D12DescriptorHeap> texHeap;
    std::vector<ComPtr<ID3D12PipelineState>> pipelines;
    ComPtr<ID3D12Resource> pixels, readback, timestampReadback;
    HANDLE completion = nullptr;
    uint64_t serial = 0, frequency = 0;
    size_t pixelCount;
    std::wstring adapter;

    Gpu(const fs::path& shaderDirectory, size_t count, std::vector<unsigned> modes) : pixelCount(count)
    {
        ComPtr<IDXGIFactory4> factory;
        check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
        for (UINT i = 0;; ++i) {
            ComPtr<IDXGIAdapter1> candidate;
            if (factory->EnumAdapters1(i, &candidate) == DXGI_ERROR_NOT_FOUND) break;
            if (!candidate) continue;
            DXGI_ADAPTER_DESC1 desc{};
            candidate->GetDesc1(&desc);
            if (desc.VendorId != 0x10de || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) continue;
            if (SUCCEEDED(D3D12CreateDevice(candidate.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)))) {
                adapter = desc.Description;
                break;
            }
        }
        if (!device) throw std::runtime_error("No physical NVIDIA D3D12 adapter.");
        D3D12_FEATURE_DATA_D3D12_OPTIONS1 options{};
        check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &options, sizeof(options)), "Get GPU wave properties");
        if (!options.WaveOps || options.WaveLaneCountMin != 32 || options.WaveLaneCountMax != 32)
            throw std::runtime_error("The directional shader uses one 32-lane wave per pixel.");
        D3D12_COMMAND_QUEUE_DESC queueDesc{};
        check(device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
        check(queue->GetTimestampFrequency(&frequency), "GetTimestampFrequency");
        check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)), "CreateCommandAllocator");
        check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                       IID_PPV_ARGS(&list)), "CreateCommandList");
        check(list->Close(), "Close list");
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
        completion = CreateEvent(nullptr, FALSE, FALSE, nullptr);
        if (!completion) throw std::runtime_error("CreateEvent failed.");

        D3D12_ROOT_PARAMETER params[12]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.Num32BitValues = sizeof(Settings) / 4;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[2].Descriptor.ShaderRegister = 1;
        params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        for (UINT i = 4; i < 9; ++i) {
            params[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
            params[i].Descriptor.ShaderRegister = i - 2;
        }
        for(UINT i=9;i<11;i++){params[i].ParameterType=D3D12_ROOT_PARAMETER_TYPE_UAV;params[i].Descriptor.ShaderRegister=i-8;}
        D3D12_ROOT_SIGNATURE_DESC rootDesc{};
        rootDesc.NumParameters = std::size(params);
        rootDesc.pParameters = params;
        D3D12_DESCRIPTOR_RANGE range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV,2,7,0,0};
        params[11].ParameterType=D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;params[11].DescriptorTable.NumDescriptorRanges=1;params[11].DescriptorTable.pDescriptorRanges=&range;
        D3D12_STATIC_SAMPLER_DESC sampler{};sampler.Filter=D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;sampler.AddressU=D3D12_TEXTURE_ADDRESS_MODE_WRAP;sampler.AddressV=sampler.AddressW=D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        sampler.ComparisonFunc=D3D12_COMPARISON_FUNC_ALWAYS;sampler.MaxLOD=D3D12_FLOAT32_MAX;sampler.MaxAnisotropy=1;D3D12_STATIC_SAMPLER_DESC filters[2]{sampler,sampler};
        filters[1].ShaderRegister=1;filters[1].Filter=D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        rootDesc.NumStaticSamplers=2;rootDesc.pStaticSamplers=filters;
        ComPtr<ID3DBlob> signature, log;
        check(D3D12SerializeRootSignature(&rootDesc, D3D_ROOT_SIGNATURE_VERSION_1, &signature, &log), "SerializeRootSignature");
        check(device->CreateRootSignature(0, signature->GetBufferPointer(), signature->GetBufferSize(),
                                         IID_PPV_ARGS(&root)), "CreateRootSignature");
        if (modes.empty()) throw std::runtime_error("Provide at least one shader.");
        pipelines.resize(*std::max_element(modes.begin(),modes.end())+1);
        for (auto i : modes) {
            std::ifstream file(shaderDirectory / (std::to_string(i) + ".dxil"), std::ios::binary);
            std::vector<char> shader((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            if (shader.empty()) throw std::runtime_error("Missing shader bytecode");
            D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
            pso.pRootSignature = root.Get();
            pso.CS = {shader.data(), shader.size()};
            check(device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&pipelines[i])), "CreateComputePipelineState");
        }

        const size_t bytes = count * sizeof(Float4);
        pixels = buffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        readback = buffer(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        timestampReadback = buffer(64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_QUERY_HEAP_DESC queries{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 8, 0};
        check(device->CreateQueryHeap(&queries, IID_PPV_ARGS(&timestamps)), "CreateQueryHeap");
    }

    ~Gpu() { if (completion) CloseHandle(completion); }

    ComPtr<ID3D12Resource> buffer(size_t bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state,
                                 D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE)
    {
        D3D12_HEAP_PROPERTIES props{};
        props.Type = heap;
        props.CreationNodeMask = props.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = bytes;
        desc.Height = 1;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = flags;
        ComPtr<ID3D12Resource> resource;
        check(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                              IID_PPV_ARGS(&resource)), "CreateCommittedResource");
        return resource;
    }

    void begin()
    {
        check(allocator->Reset(), "Reset allocator");
        check(list->Reset(allocator.Get(), nullptr), "Reset list");
    }

    void submit()
    {
        check(list->Close(), "Close list");
        ID3D12CommandList* commands[] = {list.Get()};
        queue->ExecuteCommandLists(1, commands);
        check(queue->Signal(fence.Get(), ++serial), "Signal fence");
        check(fence->SetEventOnCompletion(serial, completion), "SetEventOnCompletion");
        const DWORD wait = WaitForSingleObject(completion, 60000);
        // Device removal signals fences with UINT64_MAX. A signaled event alone
        // does not prove that this list executed or its readback is current.
        if (fence->GetCompletedValue() == UINT64_MAX) {
            check(device->GetDeviceRemovedReason(), "GPU device removed");
            throw std::runtime_error("Device removed while waiting for the GPU fence.");
        }
        if (wait != WAIT_OBJECT_0) {
            check(device->GetDeviceRemovedReason(), "GPU device status");
            throw std::runtime_error("GPU fence wait failed or timed out.");
        }
    }

    void transition(ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
    {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition = {resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
        list->ResourceBarrier(1, &barrier);
    }

    template<class T>
    ComPtr<ID3D12Resource> upload(const std::vector<T>& data)
    {
        size_t bytes = data.size() * sizeof(T);
        auto staging = buffer(bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto target = buffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        void* mapping = nullptr;
        D3D12_RANGE none{0, 0};
        check(staging->Map(0, &none, &mapping), "Map upload");
        memcpy(mapping, data.data(), bytes);
        staging->Unmap(0, nullptr);
        begin();
        list->CopyResource(target.Get(), staging.Get());
        transition(target.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        submit();
        return target;
    }

    ComPtr<ID3D12Resource> active,arguments,countReadback;
    ComPtr<ID3D12CommandSignature> indirectSignature;
    void initCompact() {
        active=buffer((pixelCount+1)*4,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        arguments=buffer(36,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        countReadback=buffer(8,D3D12_HEAP_TYPE_READBACK,D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_INDIRECT_ARGUMENT_DESC arg{};arg.Type=D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
        D3D12_COMMAND_SIGNATURE_DESC sig{};sig.NumArgumentDescs=1;sig.pArgumentDescs=&arg;sig.ByteStride=12;
        check(device->CreateCommandSignature(&sig,nullptr,IID_PPV_ARGS(&indirectSignature)),"Create dispatch signature");
    }
    void computeBarrier() {
        D3D12_RESOURCE_BARRIER b{};b.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;list->ResourceBarrier(1,&b);
    }
};

std::vector<uint8_t> bytes(const fs::path& path)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() <= 0) throw std::runtime_error("Missing or empty input: " + path.string());
    std::vector<uint8_t> data(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(data.data()), data.size()))
        throw std::runtime_error("Cannot read " + path.string());
    return data;
}
