// Compile check for a single 16-panel receiver and one imported sky sample.
#include "reuse.hlsli"

StructuredBuffer<float4> tables : register(t0); // receiver RGB, source probability
StructuredBuffer<float4> lights : register(t1); // unit RGB, independent local shift
StructuredBuffer<uint> route : register(t2);     // tour position -> panel ID
StructuredBuffer<uint2> ranges : register(t3);   // [first, end) per panel
StructuredBuffer<float4> hits : register(t4);    // Hilbert-ordered c_i and visibility
RWStructuredBuffer<float3> result : register(u0);
cbuffer Receiver : register(b0) {
    uint sourceID;
    float2 randomPair;
    float draw;
    float radius;
    uint adaptive;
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
    uint order[16];
    float3 color[16];
    float brightness = 0.;
    [unroll] for (uint j = 0; j < 16; ++j) {
        bins[j] = tables[j].rgb;
        src[j] = tables[j].w;
        order[j] = route[j];
        color[j] = lights[j].rgb;
        brightness += dot(bins[j], 1.)/3.;
    }
    GlintPanelPMF(bins, dst);
    uint id = GlintReceive(sourceID, src, dst, randomPair);
    float4 widths;
    uint4 ids = GlintVisits(dst, order, color, radius, id, draw, brightness,
                            adaptive != 0, widths);
    float3 rgb = 0;
    for (uint j = 0; j < 16; ++j) {
        float4 mask = float4(ids == j) * float4(widths > 0);
        uint count = uint(dot(mask, 1.));
        if (!count || dst[j] == 0) continue;
        float portion = dot(mask, widths) / count;
        uint2 range = ranges[j];
        float total = dot(bins[j], 1.);
        float shift = frac(lights[j].w * count);
        uint n = 0;
        float sum = 0.;
        for (uint i = range.x; i < range.y; ++i) {
            float4 hit = hits[i];
            sum += dot(hit.rgb, 1.);
            uint previous = n;
            while (n < count && (total*(n+shift) < count*sum || i+1 == range.y))
                ++n;
            if (n > previous) {
                // Replace hit.w by one shadow query for this distinct direction.
                rgb += GlintVisible(hit.rgb, bins[j], dst[j], portion*(n-previous), hit.w>0);
            }
        }
    }
    result[0] = rgb;
    float weight = sourceMeanScore / GlintSkyScore(sourceSky);
    result[1] = GlintWithSun(localSum, weight * receiverSky, 1, solar);
}
