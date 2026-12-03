// Compilation fixture for the public shader includes.
#include "../ibl/packed.hlsli"
#include "../solar/cell.hlsli"
StructuredBuffer<uint> words : register(t0);
StructuredBuffer<uint4> layers : register(t1);
StructuredBuffer<float> supports : register(t2);
StructuredBuffer<float4> inputs : register(t3);
RWStructuredBuffer<float4> output : register(u0);
cbuffer Config : register(b0) { uint levelCount; uint paddedParents; uint parent; }
[numthreads(1,1,1)]
void main()
{
    float4 query=inputs[0];
    output[0]=float4(GlintFootprint(words,layers,supports,levelCount,
                                   query.xy,query.zw,parent,paddedParents),0);
    float4 m=GlintCellMoments(inputs[1].xy,inputs[1].zw,inputs[2].xy);
    output[1]=m;
    output[2]=float4(GlintSolarRGB(m,inputs[3].xyz,inputs[4].xyz,
                                  inputs[5].xyz,inputs[6].xyz),1);
}
