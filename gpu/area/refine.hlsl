// Table 1, second pass. Each selected pixel has 128 tile groups.
// Reuse a prepared 16-segment contour within each group.
#include "surface.hlsli"
#include "physical.hlsli"

// All members of each material-tile wave see the same pixel and rectangle.
static const uint TS = 16;
groupshared float2 tailPoints[64];
groupshared float4 tailBounds[4 * 32];
groupshared float2 tailStrip[4];
groupshared float2 tailCenter;
groupshared float tailOrientation;
groupshared uint tailUsable;

float2 TailPoint(uint e, uint t) {
    return tailPoints[(e * TS + t) & 63];
}
float4 TailUnion(float4 a, float4 b) {
    return float4(min(a.xy, b.xy), max(a.zw, b.zw));
}
bool TailOverlap(float4 b, float2 lo, float2 hi) {
    return all(b.xy <= hi) && all(b.zw >= lo);
}

void TailPrepare(Query q, float3 cen, float3 ax, float3 ay, uint lane) {
    float3 corners[4] = {cen - ax - ay, cen + ax - ay, cen + ax + ay, cen - ax + ay};
    for (uint i = lane; i < 64; i += 32) {
        uint e = i / TS, t = i % TS;
        float3 l = t == 0 ? corners[e] : lerp(corners[e], corners[(e + 1) & 3], float(t) / TS);
        tailPoints[i] = LampFanHalf(q.view, l);
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) {
        tailOrientation = sign(dot(cross(ax, ay), cen));
        tailCenter = LampFanHalf(q.view, (corners[0] + corners[1] + corners[2] + corners[3]) * .25);
        bool regular = cen.z - abs(ax.z) - abs(ay.z) > 1e-6 && tailOrientation != 0 && budget == TS;
        [unroll] for (uint i = 0; i < 4; i++) {
            float2 a = TailPoint(i, 0), b = TailPoint(i, 16), c = TailPoint((i + 2) & 3, 0);
            regular = regular && tailOrientation * AuthorRichCross(b - a, c - b) > 0;
        }
        tailUsable = regular;
    }
    if (lane < 4) {
        float2 a = TailPoint(lane, 0), b = TailPoint(lane, 16), d = b - a;
        float2 n = float2(-d.y, d.x);
        float lo = 0, hi = 0;
        [unroll] for (uint j = 1; j < TS; j++) {
            float h = dot(n, TailPoint(lane, j) - a);
            lo = min(lo, h);
            hi = max(hi, h);
        }
        float pad = 3e-7 * (abs(n.x) + abs(n.y));
        tailStrip[lane] = float2(lo - pad, hi + pad);
    }
    for (uint k = lane; k < 64; k += 32) {
        uint e = k / TS, t = k % TS;
        float2 a = TailPoint(e, t), b = TailPoint(e, t + 1);
        tailBounds[e * 32 + TS + t] = float4(min(a, b), max(a, b));
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint off = 8; off > 0; off >>= 1) {
        if (lane < 4 * off) {
            uint e = lane / off, node = off + (lane % off);
            tailBounds[e * 32 + node] =
                TailUnion(tailBounds[e * 32 + node * 2], tailBounds[e * 32 + node * 2 + 1]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

float4 TailPiece(Query q, AuthorRichPolygon domain, float2 a, float2 b, float2 c, float2 lo, float2 hi,
                 float2 p0, float2 du, float2 dv, float2 delta, float uvSign, float2 sigma, float3 eta,
                 float3 k, float alpha) {
    if (any(max(a, max(b, c)) < lo) || any(min(a, min(b, c)) > hi)) return 0;
    float w = sign(AuthorRichCross(b - a, c - a));
    if (w == 0) return 0;
    LampFanClipLine(a, b, w, p0, du, dv, domain);
    if (domain.count >= 3) LampFanClipLine(b, c, w, p0, du, dv, domain);
    if (domain.count >= 3) LampFanClipLine(c, a, w, p0, du, dv, domain);
    if (domain.count < 3) return 0;
    return (tailOrientation * w) *
           LampFanIntegrate(q, domain, p0, du, dv, delta, uvSign, sigma, eta, k, alpha);
}

float4 TailFace(Query q, float3 cen, float3 ax, float3 ay, float2 p0, float2 p1, float2 p2, float2 delta,
                float uvSign, float2 sigma, float2 lo, float2 hi, float3 eta, float3 k, float alpha,
                uint segments) {
    if (!tailUsable)
        return LampFanFace(q, cen, ax, ay, p0, p1, p2, delta, uvSign, sigma, lo, hi, eta, k, alpha,
                           segments);
    if (any(lo >= hi) || lo.x + lo.y >= 1) return 0;
    AuthorRichPolygon domain = (AuthorRichPolygon)0;
    if (all(lo == 0) && all(hi == 1)) {
        domain.count = 3;
        domain.points[0] = 0;
        domain.points[1] = float2(1, 0);
        domain.points[2] = float2(0, 1);
    } else {
        domain.count = 4;
        domain.points[0] = lo;
        domain.points[1] = float2(hi.x, lo.y);
        domain.points[2] = hi;
        domain.points[3] = float2(lo.x, hi.y);
        if (hi.x + hi.y > 1) domain = AuthorRichPolygonClip(domain, float3(-1, -1, 1));
        if (domain.count < 3) return 0;
    }
    float2 lower = min(p0, min(p1, p2)), upper = max(p0, max(p1, p2)), du = p1 - p0, dv = p2 - p0;
    float4 total = 0;
    AuthorRichPolygon base = domain;
    uint active = 0;
    [unroll] for (uint e = 0; e < 4; e++) {
        float2 a = TailPoint(e, 0), b = TailPoint(e, 16), d = b - a;
        float2 n = float2(-d.y, d.x);
        float h0 = dot(n, p0 - a), h1 = dot(n, p1 - a), h2 = dot(n, p2 - a);
        if (TailOverlap(tailBounds[e * 32 + 1], lower, upper) && min(h0, min(h1, h2)) <= tailStrip[e].y &&
            max(h0, max(h1, h2)) >= tailStrip[e].x)
            active |= 1u << e;
        if (base.count >= 3) LampFanClipLine(a, b, tailOrientation, p0, du, dv, base);
    }
    if (base.count >= 3) total = LampFanIntegrate(q, base, p0, du, dv, delta, uvSign, sigma, eta, k, alpha);
    while (active) {
        uint e = firstbitlow(active);
        active &= active - 1;
        uint visits = 2u;
        while (visits) {
            uint node = firstbitlow(visits);
            visits &= visits - 1;
            if (!TailOverlap(tailBounds[e * 32 + node], lower, upper)) continue;
            uint depth = firstbithigh(node), span = TS >> depth, left = (node - (1u << depth)) * span;
            total += (node >= 8 ? 4.f / 3.f : 1.f) * TailPiece(q, domain, TailPoint(e, left),
                                                               TailPoint(e, left + span / 2),
                                                               TailPoint(e, left + span), lower, upper, p0,
                                                               du, dv, delta, uvSign, sigma, eta, k, alpha);
            if (node < 8) visits |= 3u << (node * 2);
        }
    }
    return total;
}
RWStructuredBuffer<uint> livePixels : register(u1);
RWStructuredBuffer<float4> partial : register(u2);
[numthreads(32, 1, 1)]
void main(uint3 id : SV_GroupID, uint lane : SV_GroupIndex) {
    uint slot = id.y;
    if (slot >= min(livePixels[0], 1024u)) return;
    uint pix = livePixels[1 + slot];
    float4 P = gb[pix * 5], T = gb[pix * 5 + 1], B = gb[pix * 5 + 2], N = gb[pix * 5 + 3],
           V = gb[pix * 5 + 4];
    if (P.w != 1) {
        if (lane == 0) partial[128 * slot + id.x] = 0;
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
        if (lane == 0) partial[128 * slot + id.x] = 0;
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
    bool tailPrepared = false;
    int2 start = (int2)floor((center - sigma) / 8), end = (int2)ceil((center + sigma) / 8);
    int cols = end.x - start.x;
    [loop] for (int ix = int(id.x); ix < cols * (end.y - start.y); ix += 128) {
        int x = start.x + ix % cols, y = start.y + ix / cols;
        int2 tile = int2(x, y);
        float4 big = boundAt(tile, 3);
        if (any(big.xy > box.zw) || any(big.zw < box.xy)) continue;
        if (!tailPrepared) {
            TailPrepare(q, cen, ax, ay, lane);
            tailPrepared = true;
        }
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
                sum += TailFace(q, cen, ax, ay, p0, p1, p2, delta, side ? -1 : 1, sigma, lo, hi, etaAl, kAl,
                                .04, budget);
            }
        }
    }
    sum = WaveActiveSum(sum);
    if (lane == 0) {
        partial[128 * slot + id.x] = sum;
    }
}
