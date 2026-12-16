// Compile check for a single 16-panel receiver and one imported sky sample.
#include "reuse.hlsli"

StructuredBuffer<float4> tables : register(t0); // receiver RGB, source probability
StructuredBuffer<float3> witness : register(t1); // independently chosen receiver hit
RWStructuredBuffer<float3> result : register(u0);
cbuffer Receiver : register(b0) {
    uint sourceID;
    float2 randomPair;
    uint visibleMask;
    float3 localSum;
    float sourceMeanScore;
    float3 sourceSky;
    float3 receiverSky;
    float3 solar;
};

[numthreads(1,1,1)]
void main() {
    float3 bins[16];
    float src[16], dst[16];
    [unroll] for (uint j = 0; j < 16; ++j) {
        bins[j] = tables[j].rgb;
        src[j] = tables[j].w;
    }
    GlintPanelPMF(bins, dst);
    uint id = GlintReceive(sourceID, src, dst, randomPair);
    result[0] = GlintVisible(witness[id], bins[id], dst[id], (visibleMask & (1u << id)) != 0);
    float weight = sourceMeanScore / GlintSkyScore(sourceSky);
    result[1] = GlintWithSun(localSum, weight * receiverSky, 1, solar);
}
