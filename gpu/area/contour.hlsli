// The six-chord rule splits edges 0 and 2. Eight boundary slots allow
// unsplit edges to use the same clipping and candidate tests.
struct FastLampShape {
    float2 origin;
    float4 nx, ny, offset;
    uint valid;
    uint wcMerge;
#if SIX_CHORDS
    float4 firstNx, firstNy, firstOffset, secondNx, secondNy, secondOffset, signs;
#if SIX_CHORDS
    float4 contourBox, contourSupport;
    uint splitOK;
    float3 diag;
    float4 p0x, p0y, p0b, p1x, p1y, p1b;
#endif
#endif
};

#ifndef WC_MEAN_INCLUDED
#define WC_MEAN_INCLUDED

// A convex axis-aligned enclosure of the corrected contour also encloses any
// positive-mass weighted mean. Bound all four validity tests of AuthorRichWeight
// on that enclosure before admitting a shared directional evaluation.
bool WCSmoothDomain(float4 extent, float3 view) {
    float2 absMax = max(abs(extent.xy), abs(extent.zw));
    float z2min = 1 - dot(absMax, absMax);
    if (z2min <= 1e-6 || view.z <= 1e-6) return false;
    float zmin = sqrt(z2min);
    float2 vxyMin = min(view.xy * extent.xy, view.xy * extent.zw);
    float vhmin = vxyMin.x + vxyMin.y + view.z * zmin;
    return vhmin > 1e-6 && 2 * vhmin * zmin - view.z > 1e-6;
}

float4 WCShadePiece(FastLampShape shape, Query q, float2 origin, float2 du, float2 dv, float3 moments,
                    float2 delta, float uvSign, float2 sigma, float3 eta, float3 extinction, float alpha) {
    if (!shape.wcMerge)
        return AuthorRichShade(q, origin, du, dv, moments, delta, uvSign, sigma, eta, extinction, alpha);
    if (moments.x <= 0) return 0;
    float2 uv = moments.yz / moments.x;
    float2 p = origin + uv.x * du + uv.y * dv;
    float a = moments.x * AuthorRichKernel(uvSign * uv - delta, sigma);
    return float4(a, a * (p - shape.origin), 0);
}

float4 WCFinish(FastLampShape shape, Query q, float4 total, float3 eta, float3 extinction, float alpha) {
    float mass = total.x;
    if (mass <= 0) return 0;
    float2 p = shape.origin + total.yz / mass;
    float3 h = float3(p, sqrt(max(0, 1 - dot(p, p))));
    float vh = dot(q.view, h), rz = 2 * vh * h.z - q.view.z;
    if (q.view.z <= 0 || vh <= 0 || rz <= 0 || h.z <= 0) return float4(0, 0, 0, mass);
    float G = AuthorRichG1(q.view.z, alpha) * AuthorRichG1(rz, alpha);
    float3 F = AuthorRichFresnel(vh, eta, extinction);
    return float4(mass * (F * (G * vh / (q.view.z * h.z))), mass);
}
#endif
float2 FastLampNormal(float2 edge, float orient) {
    return orient * float2(-edge.y, edge.x);
}

FastLampShape FastLampPrepare(Query q, float3 cen, float3 ax, float3 ay) {
    FastLampShape s = (FastLampShape)0;
#if SIX_CHORDS
    // Called within FastLampPrepare. All polygon vertices are relative to s.origin.
    // The physical projection and the corrected endpoints stay in a small local
    // coordinate system throughout the half-edge intersection.
    float3 corners[4] = {cen - ax - ay, cen + ax - ay, cen + ax + ay, cen - ax + ay};
    float2 raw[8], quarter[8], edgeNormal[8], boundary[8];
    float displacement[8], edgeLength[8];
    if (cen.z <= abs(ax.z) + abs(ay.z)) return s;
    float orientation = sign(dot(cross(ax, ay), cen));
    if (orientation == 0) return s;
    float3 centralHalf = q.view + normalize(cen);
    if (dot(centralHalf, centralHalf) < 1e-12) return s;
    s.origin = normalize(centralHalf).xy;
    [unroll] for (uint j = 0; j < 4; j++) {
        float3 a = corners[j], b = corners[(j + 1) & 3];
        float3 h0 = q.view + normalize(a), hm = q.view + normalize(a + b);
        float3 hq0 = q.view + normalize(3 * a + b), hq1 = q.view + normalize(a + 3 * b);
        if (min(min(dot(h0, h0), dot(hm, hm)), min(dot(hq0, hq0), dot(hq1, hq1))) < 1e-12) return s;
        raw[2 * j] = normalize(h0).xy - s.origin;
        raw[2 * j + 1] = normalize(hm).xy - s.origin;
        quarter[2 * j] = normalize(hq0).xy - s.origin;
        quarter[2 * j + 1] = normalize(hq1).xy - s.origin;
    }
    uint splitMask = 5u; // physical edges 0 and 2
    [unroll] for (uint k = 0; k < 8; k++) {
        uint j = k >> 1;
        if ((splitMask & (1u << j)) == 0) {
            // One physical edge and its midpoint define a corrected full chord.
            float2 whole = raw[(2 * j + 2) & 7] - raw[2 * j];
            edgeLength[k] = length(whole);
            if (edgeLength[k] < 1e-8) return s;
            edgeNormal[k] = FastLampNormal(whole, orientation) / edgeLength[k];
            displacement[k] = (2.0 / 3.0) * dot(edgeNormal[k], raw[2 * j + 1] - raw[2 * j]);
            continue;
        }
        float2 edge = raw[(k + 1) & 7] - raw[k];
        edgeLength[k] = length(edge);
        if (edgeLength[k] < 1e-8) return s;
        float2 n = FastLampNormal(edge, orientation) / edgeLength[k];
        edgeNormal[k] = n;
        displacement[k] = (2.0 / 3.0) * dot(n, quarter[k] - raw[k]);
    }
    float2 lower = 1e20, upper = -1e20;
    [unroll] for (uint k = 0; k < 8; k++) {
        uint prev = (k + 7) & 7;
        float2 a = edgeNormal[prev], b = edgeNormal[k];
        float cp = displacement[prev], cn = displacement[k];
        float det = a.x * b.y - a.y * b.x;
        float limit = .02 * min(edgeLength[prev], edgeLength[k]);
        float2 shift = 0;
        if (abs(det) > 1e-3) shift = float2(cp * b.y - cn * a.y, a.x * cn - b.x * cp) / det;
        // When almost coincident, two nearly parallel displaced lines can
        // meet far along the tangent. Resolve their mean normal equation.
        if (abs(det) <= 1e-3 || dot(shift, shift) > limit * limit) {
            float2 n = a + b;
            float nn = dot(n, n);
            if (nn < 1e-5) return s;
            shift = (cp + cn) * n / nn;
        }
        // The preliminary physical cone in CullPixels is expanded by 4%.
        // Consecutive raw projections are at most two cone radii apart.
        if (dot(shift, shift) > limit * limit) return s;
        boundary[k] = raw[k] + shift;
        lower = min(lower, boundary[k]);
        upper = max(upper, boundary[k]);
    }
    // The unused midpoint is collinear with the joined corrected endpoints.
    // Compute the bounds of the actual six-vertex polygon.
    lower = 1e20;
    upper = -1e20;
    [unroll] for (uint j = 0; j < 4; j++) {
        if ((splitMask & (1u << j)) == 0)
            boundary[2 * j + 1] = .5 * (boundary[2 * j] + boundary[(2 * j + 2) & 7]);
        lower = min(lower, min(boundary[2 * j], boundary[2 * j + 1]));
        upper = max(upper, max(boundary[2 * j], boundary[2 * j + 1]));
    }
    [unroll] for (uint k = 0; k < 8; k++) {
        float2 a = boundary[k], b = boundary[(k + 1) & 7];
        if (orientation * (a.x * b.y - a.y * b.x) <= 0) return s;
    }
    s.contourBox = float4(s.origin + lower - 2e-5, s.origin + upper + 2e-5);
    [unroll] for (uint j = 0; j < 4; j++) {
        float2 a = boundary[2 * j], m = boundary[2 * j + 1], b = boundary[(2 * j + 2) & 7];
        float2 n = FastLampNormal(b - a, orientation);
        if (dot(n, boundary[(2 * j + 4) & 7] - a) <= 0 || dot(n, boundary[(2 * j + 6) & 7] - a) <= 0)
            return s;
        float2 left = FastLampNormal(m - a, orientation), right = FastLampNormal(b - m, orientation);
        s.nx[j] = n.x;
        s.ny[j] = n.y;
        s.offset[j] = -dot(n, a);
        s.firstNx[j] = left.x;
        s.firstNy[j] = left.y;
        s.firstOffset[j] = -dot(left, a);
        s.secondNx[j] = right.x;
        s.secondNy[j] = right.y;
        s.secondOffset[j] = -dot(right, m);
        s.signs[j] = -sign(dot(n, m - a));
        if ((splitMask & (1u << j)) == 0) s.signs[j] = 0;
        // A support slab contains all eight vertices, including an outward
        // midpoint. This makes the original four-lane angular SAT conservative.
        float support = dot(n, boundary[0]);
        [unroll] for (uint k = 1; k < 8; k++) support = min(support, dot(n, boundary[k]));
        s.contourSupport[j] = -support;
    }
    // A common diagonal separates the two convex chains. Both pentagons must
    // satisfy the turn tests in the actual corrected polygon, including the joins.
    [unroll] for (uint trial = 0; trial < 2; trial++) {
        uint begin = 2 * trial + 1;
        bool good = true;
        [unroll] for (uint part = 0; part < 2; part++) {
            uint k = begin + 4 * part;
            [unroll] for (uint i = 0; i < 5; i++) {
                float2 u = boundary[(k + i) & 7], v = boundary[(k + (i + 1) % 5) & 7],
                       w = boundary[(k + (i + 2) % 5) & 7];
                float2 e = v - u, f = w - v;
                float turn = orientation * (e.x * f.y - e.y * f.x);
                bool redundant = false;
                uint mid = (k + (i + 1) % 5) & 7;
                redundant = i < 3 && (mid & 1) && (splitMask & (1u << (mid >> 1))) == 0;
                good = good && (turn > 0 || redundant);
            }
        }
        if (good && !s.splitOK) {
            s.splitOK = 1;
            [unroll] for (uint j = 0; j < 4; j++) {
                uint k = (begin + j) & 7;
                float2 a = boundary[k], b = boundary[(k + 1) & 7], n = FastLampNormal(b - a, orientation);
                if ((splitMask & (1u << (k >> 1))) == 0) {
                    a = boundary[k & 6u];
                    b = boundary[((k & 6u) + 2) & 7];
                    n = FastLampNormal(b - a, orientation);
                }
                s.p0x[j] = n.x;
                s.p0y[j] = n.y;
                s.p0b[j] = -dot(n, a);
                k = (k + 4) & 7;
                a = boundary[k];
                b = boundary[(k + 1) & 7];
                n = FastLampNormal(b - a, orientation);
                if ((splitMask & (1u << (k >> 1))) == 0) {
                    a = boundary[k & 6u];
                    b = boundary[((k & 6u) + 2) & 7];
                    n = FastLampNormal(b - a, orientation);
                }
                s.p1x[j] = n.x;
                s.p1y[j] = n.y;
                s.p1b[j] = -dot(n, a);
            }
            float2 a = boundary[(begin + 4) & 7], n = FastLampNormal(boundary[begin] - a, orientation);
            s.diag = float3(n, -dot(n, a));
        }
    }

    s.valid = 1;
    return s;

#else
    // Keep the original horizon-clipped solver for the small set of shading
    // points whose physical lamp crosses the horizon or has an antipodal ray.
    if (cen.z <= abs(ax.z) + abs(ay.z)) return s;
    float orient = sign(dot(cross(ax, ay), cen));
    if (orient == 0) return s;
    float3 points[4] = {cen - ax - ay, cen + ax - ay, cen + ax + ay, cen - ax + ay};
    float2 corner[4];
    s.origin = normalize(q.view + normalize(cen)).xy;
    [unroll] for (uint j = 0; j < 4; ++j) {
        float3 bis = q.view + normalize(points[j]);
        if (dot(bis, bis) < 1e-12) return s;
        corner[j] = normalize(bis).xy - s.origin;
    }
    [unroll] for (uint j = 0; j < 4; ++j) {
        uint next = (j + 1) & 3;
        float2 a = corner[j], b = corner[next], n = FastLampNormal(b - a, orient);
        if (dot(n, corner[(j + 2) & 3] - a) <= 0 || dot(n, corner[(j + 3) & 3] - a) <= 0) return s;
        float offset = -dot(n, a);
        s.nx[j] = n.x;
        s.ny[j] = n.y;
#if CORRECTED
        float2 mid = normalize(q.view + normalize(points[j] + points[next])).xy - s.origin;
        float sag = dot(n, mid - a);
        // The integral of a parabolic bow of peak height d over [0,1] is
        // 2d/3. Translate the entire supporting line by this signed mean.
        offset -= 2.0 / 3.0 * sag;
#endif
        s.offset[j] = offset;
    }
    s.valid = 1;
    return s;
#endif
}

RichVertex FastLampVertex(float4 edges) {
    RichVertex v;
    v.edges = edges;
    v.horizon = 1;
    v.front = 1;
    v.outside = (edges.x < 0 ? 1u : 0u) | (edges.y < 0 ? 2u : 0u) | (edges.z < 0 ? 4u : 0u) |
                (edges.w < 0 ? 8u : 0u);
    return v;
}

float4 FastLampFace(FastLampShape s, Query q, float2 p0, float2 p1, float2 p2, float2 delta, float signUV,
                    float2 sigma, float2 lo, float2 hi, float3 eta, float3 k, float alpha) {
    if (any(lo >= hi) || lo.x + lo.y >= 1) return 0;
    if (!s.valid) {
        float3 exactVertices =
            RichLeaf(RichEvaluate(q, p0), RichEvaluate(q, p1), RichEvaluate(q, p2), lo, hi);
        return AuthorRichShade(q, p0, p1 - p0, p2 - p0, exactVertices, delta, signUV, sigma, eta, k, alpha);
    }
    float2 a = p0 - s.origin, b = p1 - s.origin, c = p2 - s.origin;
#if SIX_CHORDS
    if (s.splitOK) {
        float3 d = float3(dot(s.diag.xy, a), dot(s.diag.xy, b), dot(s.diag.xy, c)) + s.diag.z;
        float3 result = 0;
        if (max(d.x, max(d.y, d.z)) >= 0) {
            RichVertex v0 = FastLampVertex(a.x * s.p0x + a.y * s.p0y + s.p0b);
            RichVertex v1 = FastLampVertex(b.x * s.p0x + b.y * s.p0y + s.p0b);
            RichVertex v2 = FastLampVertex(c.x * s.p0x + c.y * s.p0y + s.p0b);
            v0.horizon = d.x;
            v1.horizon = d.y;
            v2.horizon = d.z;
            v0.outside |= d.x < 0 ? 16u : 0u;
            v1.outside |= d.y < 0 ? 16u : 0u;
            v2.outside |= d.z < 0 ? 16u : 0u;
            result = RichLeaf(v0, v1, v2, lo, hi);
        }
        if (min(d.x, min(d.y, d.z)) < 0) {
            RichVertex v0 = FastLampVertex(a.x * s.p1x + a.y * s.p1y + s.p1b);
            RichVertex v1 = FastLampVertex(b.x * s.p1x + b.y * s.p1y + s.p1b);
            RichVertex v2 = FastLampVertex(c.x * s.p1x + c.y * s.p1y + s.p1b);
            v0.horizon = -d.x;
            v1.horizon = -d.y;
            v2.horizon = -d.z;
            v0.outside |= d.x > 0 ? 16u : 0u;
            v1.outside |= d.y > 0 ? 16u : 0u;
            v2.outside |= d.z > 0 ? 16u : 0u;
            result += RichLeaf(v0, v1, v2, lo, hi);
        }
        return WCShadePiece(s, q, p0, p1 - p0, p2 - p0, result, delta, signUV, sigma, eta, k, alpha);
    }
#endif

    float4 eA = a.x * s.nx + a.y * s.ny + s.offset, eB = b.x * s.nx + b.y * s.ny + s.offset,
           eC = c.x * s.nx + c.y * s.ny + s.offset;
    float3 moments = RichLeaf(FastLampVertex(eA), FastLampVertex(eB), FastLampVertex(eC), lo, hi);
#if SIX_CHORDS
    float4 lA = a.x * s.firstNx + a.y * s.firstNy + s.firstOffset,
           lB = b.x * s.firstNx + b.y * s.firstNy + s.firstOffset;
    float4 lC = c.x * s.firstNx + c.y * s.firstNy + s.firstOffset;
    float4 rA = a.x * s.secondNx + a.y * s.secondNy + s.secondOffset,
           rB = b.x * s.secondNx + b.y * s.secondNy + s.secondOffset;
    float4 rC = c.x * s.secondNx + c.y * s.secondNy + s.secondOffset;
    [loop] for (uint j = 0; j < 4; ++j) {
        float sg = s.signs[j];
        if (sg == 0) continue;
        float4 aEdges = float4(sg * float3(lA[j], rA[j], -eA[j]), 1);
        float4 bEdges = float4(sg * float3(lB[j], rB[j], -eB[j]), 1);
        float4 cEdges = float4(sg * float3(lC[j], rC[j], -eC[j]), 1);
        if (any(max(aEdges, max(bEdges, cEdges)) < 0)) continue;
        moments +=
            sg * RichLeaf(FastLampVertex(aEdges), FastLampVertex(bEdges), FastLampVertex(cEdges), lo, hi);
    }
#endif
    return WCShadePiece(s, q, p0, p1 - p0, p2 - p0, moments, delta, signUV, sigma, eta, k, alpha);
}
