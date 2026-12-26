// Physical-edge reference. The caller sets budget to 64 (square) or 128 (panels).
#include "surface.hlsli"
#include "physical.hlsli"

RWStructuredBuffer<uint> livePixels : register(u1);
[numthreads(32, 1, 1)]
void main(uint3 id : SV_GroupID, uint lane : SV_GroupIndex) {
#if PANEL_REFERENCE
    uint pix = (id.y + rowStart) * width + id.x;
#else
    uint slot = id.y * 32 + id.x;
    if (slot >= livePixels[0]) return;
    uint pix = livePixels[1 + slot];
#endif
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
    int2 start = (int2)floor((center - sigma) / 8), end = (int2)ceil((center + sigma) / 8);
    [loop] for (int y = start.y; y < end.y; y++)[loop] for (int x = start.x; x < end.x; x++) {
        int2 tile = int2(x, y);
        float4 big = boundAt(tile, 3);
        if (any(big.xy > box.zw) || any(big.zw < box.xy)) continue;
        [unroll] for (uint i = 0; i < 2; i++) {
            int2 cell = tile * 8 + int2(lane & 7, (lane >> 3) + 4 * i);
            float2 mn = saturate(center - sigma - cell), mx = saturate(center + sigma - cell);
            if (any(mn >= mx)) continue;
            float4 bnd = boundAt(cell, 0);
            if (any(bnd.xy > box.zw) || any(bnd.zw < box.xy)) continue;
            float2 A = loadNormal(cell), B1 = loadNormal(cell + int2(1, 0)),
                   C = loadNormal(cell + int2(0, 1)), D = loadNormal(cell + 1);
            [loop] for (uint side = 0; side < 2; side++) {
                float2 p0 = side ? D : A, p1 = side ? C : B1, p2 = side ? B1 : C;
                AuthorRichRegularize(B1, p0, p1, p2, side != 0);
                if (any(min(p0, min(p1, p2)) > box.zw) || any(max(p0, max(p1, p2)) < box.xy)) continue;
                float2 delta = (center - float2(cell)) - side, lo = side ? 1 - mx : mn,
                       hi = side ? 1 - mn : mx;
                sum += LampChordFace(q, cen, ax, ay, p0, p1, p2, delta, side ? -1 : 1, sigma, lo, hi, etaAl,
                                     kAl, .04, budget);
            }
        }
    }
    sum = WaveActiveSum(sum);
    if (lane == 0) {
        output[pix] = float4(sum.rgb * 400, sum.w);
    }
}
