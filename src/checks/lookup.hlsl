// Compilation fixture for the public shader includes.
#include "../ibl/packed.hlsli"
#include "../solar/cell.hlsli"
StructuredBuffer<float4> inputs : register(t3);
RWStructuredBuffer<float4> output : register(u0);
cbuffer Config : register(b0) { uint grid; uint parent; }
[numthreads(1,1,1)]
void main()
{
    float4 query = inputs[0];
    output[0] = float4(GlintFootprint(query.xy,query.zw,grid,parent),0);
    output[1] = float4(GlintTentMoments(inputs[1].xy,inputs[1].zw,inputs[2].xy,float2(1,1)),0);
}
