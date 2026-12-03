// A minimal compute entry for checking include/compilation with DXC.
#include "reuse.hlsli"

StructuredBuffer<float4> inputs : register(t0);
RWStructuredBuffer<float2> outputs : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 invocation : SV_DispatchThreadID) {
    GlintReservoir reservoir = GlintEmptyReservoir();
    for (uint source = 0; source < 2; ++source) {
        float4 candidate = inputs[2 * invocation.x + source];
        GlintStreamSample(reservoir, asuint(candidate.x), candidate.y, candidate.z, candidate.w);
    }
    outputs[invocation.x] = float2(asfloat(reservoir.sampleIndex), GlintFinalWeight(reservoir));
}
