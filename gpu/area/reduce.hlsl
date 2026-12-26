// Two indirect passes share the 1024-slot tiled scratch space of the physical
// boundary shader. The host checks its capacity on every refined frame.
RWStructuredBuffer<float4> image : register(u0);
RWStructuredBuffer<uint> active : register(u1);
#if REDUCE
RWStructuredBuffer<float4> partial : register(u2);
[numthreads(32, 1, 1)]
void Reduce(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    float4 v = 0;
    [unroll] for (uint i = 0; i < 4; i++) v += partial[128 * group.x + 32 * i + lane];
    v = WaveActiveSum(v);
    if (lane == 0) image[active[1 + group.x]] = float4(v.rgb * 400, v.w);
}
#else
RWByteAddressBuffer args : register(u2);
[numthreads(1, 1, 1)]
void Args() {
    uint n = active[0], t = min(n, 1024u);
    args.Store3(0, uint3(128, t, 1));
    args.Store3(12, uint3(t, 1, 1));
}
#endif
