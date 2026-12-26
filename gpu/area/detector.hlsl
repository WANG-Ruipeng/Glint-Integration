#define THRESHTOL 0.002f
#define TOL 0.002f
// Eight-by-eight output tile with a two-pixel halo for peak order and dilation.
RWStructuredBuffer<float4> hdr : register(u0);
RWStructuredBuffer<uint> pixels : register(u1);
groupshared float light[144];
groupshared uint seed[100];
[numthreads(8, 8, 1)]
void Detect(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID,
                                  uint lane : SV_GroupIndex) {
    int2 origin = int2(group.xy * 8);
    for (uint i = lane; i < 144; i += 64) {
        int2 p = origin + int2(i % 12, i / 12) - 2;
        precise float value = 0;
        if (all(p >= 0) && all(p < 800)) {
            float3 rgb = hdr[p.y * 800 + p.x].xyz;
            value = (rgb.x * .2126f + rgb.y * .7152f) + rgb.z * .0722f;
        }
        light[i] = value;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = lane; i < 100; i += 64) {
        uint center = (i / 10 + 1) * 12 + (i % 10 + 1);
        float v = light[center], adj = 0;
        [unroll] for (int j = -1; j <= 1; j++)[unroll] for (int k = -1; k <= 1; k++) if (j || k) adj =
            max(adj, light[int(center) + 12 * j + k]);
        bool ambiguous = v >= .05f * (1.f - THRESHTOL) && v >= adj * (1.f - TOL) &&
                         (v <= adj * (1.f + TOL) || v <= .05f * (1.f + THRESHTOL));
        bool peak = ALL_PEAKS && v >= .05f && v > adj;
        seed[i] = (ambiguous || peak) ? asuint(max(v, adj) * (1.f - TOL)) : 0x7f800000u;
    }
    GroupMemoryBarrierWithGroupSync();
    bool fix = false;
    [unroll] for (uint j = 0; j < 3; j++)[unroll] for (uint k = 0; k < 3; k++) {
        fix |= light[(local.y + 2) * 12 + local.x + 2] >= asfloat(seed[(local.y + j) * 10 + local.x + k]);
    }
    uint n = WaveActiveCountBits(fix), base = 0;
    if (n && WaveIsFirstLane()) InterlockedAdd(pixels[0], n, base);
    base = WaveReadLaneFirst(base);
    uint2 p = group.xy * 8 + local.xy;
    uint slot = base + WavePrefixCountBits(fix);
    if (fix) pixels[1 + slot] = 800 * p.y + p.x;
}
