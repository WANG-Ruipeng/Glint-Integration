// Table 1. The baseline uses four chords and the four-wave first pass
// uses six. Culling is shared by the two four-chord controls and reference.
#define C_ANGLE 64
#if SIX_CHORDS
#define THREAD_WAVES 4
#else
#define THREAD_WAVES 8
#endif

#include "surface.hlsli"
#include "contour.hlsli"
#include "candidates.hlsli"

RWStructuredBuffer<uint> livePixels : register(u1);
RWByteAddressBuffer dispatchArgs : register(u2);
[numthreads(1, 1, 1)]
void ResetList(uint3 t : SV_DispatchThreadID) {
    livePixels[0] = 0;
}

[numthreads(1, 1, 1)]
void WriteArgs(uint3 t : SV_DispatchThreadID) {
    dispatchArgs.Store3(0, uint3(32, (livePixels[0] + 31) / 32, 1));
}

[numthreads(8, 8, 1)]
void CullPixels(uint3 t : SV_DispatchThreadID) {
    uint pix = t.y * width + t.x;
    output[pix] = 0;
    float4 P = gb[pix * 5];
    bool hit = false;
    if (P.w == 1) {
        float4 T = gb[pix * 5 + 1], B = gb[pix * 5 + 2], N = gb[pix * 5 + 3], V = gb[pix * 5 + 4];
        float3 view = normalize(toLocal(V.xyz, T.xyz, B.xyz, N.xyz));
        float3 cen = toLocal(float3(-1, 2, 0) - P.xyz, T.xyz, B.xyz, N.xyz);
        float3 bis = view + normalize(cen);
        float ss = min(.9999, 1.414214 * halfSize / length(cen));
        float d = ss * sqrt(2 / (1 + sqrt(1 - ss * ss))), s = min(1., d / max(1e-9, length(bis)));
        float r = d >= length(bis) ? 2 : s * sqrt(2 / (1 + sqrt(1 - s * s)));
#if SIX_CHORDS
        r *= 1.04;
#endif
        float2 p = normalize(bis).xy;
        float4 box = float4(p - r - 1e-5, p + r + 1e-5);
        float2 uv = frac(float2(T.w, B.w)) * 1024, sigma = float2(N.w, V.w);
        int2 lo = (int2)floor((uv - sigma) / 64), hi = (int2)ceil((uv + sigma) / 64);
        [loop] for (int y = lo.y; y < hi.y && !hit; y++)[loop] for (int x = lo.x; x < hi.x && !hit; x++) {
            float4 b = boundAt(int2(x, y), 6);
            hit = all(b.xy <= box.zw) && all(b.zw >= box.xy);
        }
#if SIX_CHORDS
        // The preceding circle pass is conservative for any corrected vertex.
        // Re-query the spatial hierarchy using the corrected contour.
        if (hit) {
            float3 aim = normalize(float3(1, -1.75, 0));
            float3 ax = toLocal(float3(0, 0, halfSize), T.xyz, B.xyz, N.xyz);
            float3 ay = toLocal(cross(aim, float3(0, 0, 1)) * halfSize, T.xyz, B.xyz, N.xyz);
            if (view.z <= 0 || cen.z + abs(ax.z) + abs(ay.z) <= 0 ||
                dot(aim, float3(-1, 2, 0) - P.xyz) >= 0)
                hit = false;
            else if (!CONE_ONLY) {
                Query q = (Query)0;
                q.view = view;
                FastLampShape shape = FastLampPrepare(q, cen, ax, ay);
                if (shape.valid) {
                    hit = false;
                    [loop] for (int ey = lo.y; ey < hi.y && !hit;
                                ey++)[loop] for (int ex = lo.x; ex < hi.x && !hit; ex++) {
                        float4 tile = boundAt(int2(ex, ey), 6);
                        hit = all(tile.xy <= shape.contourBox.zw) && all(tile.zw >= shape.contourBox.xy);
                    }
                }
            }
        }

#endif
    }
    uint count = WaveActiveCountBits(hit), base = 0;
    if (count && WaveIsFirstLane()) InterlockedAdd(livePixels[0], count, base);
    base = WaveReadLaneFirst(base);
    uint slot = base + WavePrefixCountBits(hit);
    if (hit) livePixels[1 + slot] = pix;
}

groupshared float4 subtotals[THREAD_WAVES];
[numthreads(32, THREAD_WAVES, 1)]
void main(uint3 id : SV_GroupID, uint lane : SV_GroupIndex) {
    uint slot = id.y * 32 + id.x;
    if (slot >= livePixels[0]) return;
    uint pix = livePixels[1 + slot];
    float4 P = gb[pix * 5], T = gb[pix * 5 + 1], B = gb[pix * 5 + 2], N = gb[pix * 5 + 3],
           V = gb[pix * 5 + 4];
    if (P.w != 1) {
        if (lane == 0) output[pix] = 0;
        return;
    }
    Query q;
    q.view = normalize(toLocal(V.xyz, T.xyz, B.xyz, N.xyz));
    float2 center = frac(float2(T.w, B.w)) * 1024, sigma = float2(N.w, V.w);
    float3 cw = float3(-1, 2, 0) - P.xyz;
    float3 aim = normalize(float3(1, -1.75, 0));
    float3 cen = toLocal(cw, T.xyz, B.xyz, N.xyz),
           ax = toLocal(float3(0, 0, halfSize), T.xyz, B.xyz, N.xyz);
    float3 ay = toLocal(cross(aim, float3(0, 0, 1)) * halfSize, T.xyz, B.xyz, N.xyz);
    if (q.view.z <= 0 || cen.z + abs(ax.z) + abs(ay.z) <= 0 || dot(aim, cw) >= 0) {
        if (lane == 0) output[pix] = 0;
        return;
    }
    float3 a = cen - ax - ay, b = cen + ax - ay, c = cen + ax + ay, d = cen - ax + ay;
    q.edge0 = inward(a, b, cen);
    q.edge1 = inward(b, c, cen);
    q.edge2 = inward(c, d, cen);
    q.edge3 = inward(d, a, cen);
    float3 L = normalize(cen), bis = q.view + L;
    float lampSin = min(.9999, 1.414214 * halfSize / length(cen));
    float dL = lampSin * sqrt(2 / (1 + sqrt(1 - lampSin * lampSin)));
    float s = min(1., dL / max(1e-9, length(bis)));
    float rad = dL >= length(bis) ? 2 : s * sqrt(2 / (1 + sqrt(1 - s * s)));
    float2 pc = normalize(bis).xy;
    float4 box = float4(pc - rad - 2e-6, pc + rad + 2e-6);
    float4 sum = 0;
    FastLampShape shape = FastLampPrepare(q, cen, ax, ay);
    float4 wcExtent;
    shape.wcMerge = 0;
    if (shape.valid && CGetBox(shape, wcExtent)) shape.wcMerge = WCSmoothDomain(wcExtent, q.view);
    sum = CIntegrate(q, shape, cen, ax, ay, center, sigma, box, lane);
    sum = WaveActiveSum(sum);
    if ((lane & 31) == 0) subtotals[lane >> 5] = sum;
    GroupMemoryBarrierWithGroupSync();
    if (lane < 32) {
        float4 part = 0;
        if (lane < THREAD_WAVES) part = subtotals[lane];
        sum = WaveActiveSum(part);
    }
    if (lane == 0) {
        if (shape.wcMerge) sum = WCFinish(shape, q, sum, etaAl, kAl, .04);
        output[pix] = float4(sum.rgb * 400, sum.w);
    }
}
