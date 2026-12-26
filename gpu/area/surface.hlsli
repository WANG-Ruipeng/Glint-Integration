cbuffer Params : register(b0) {
    uint width, height, mapSize, mode, budget, footprint, smallLight, seed;
    float halfSize, unused1, unused2, unused3;
    uint tileSize, rowStart;
}
StructuredBuffer<float2> normals : register(t0);
StructuredBuffer<float4> gb : register(t1);
StructuredBuffer<float4> bounds : register(t2);
RWStructuredBuffer<float4> output : register(u0);
struct Query {
    float3 view, edge0, edge1, edge2, edge3;
};
static const float3 etaAl = float3(1.65700097, .88012516, .52108439);
static const float3 kAl = float3(9.22131490, 6.26778707, 4.83566175);
float3 toLocal(float3 w, float3 T, float3 B, float3 N) {
    return float3(dot(w, T), dot(w, B), dot(w, N));
}
float3 inward(float3 a, float3 b, float3 cent) {
    float3 n = normalize(cross(a, b));
    return dot(n, cent) > 0 ? n : -n;
}
float2 loadNormal(int2 a) {
    uint2 w = asuint(a) & 1023;
    return normals[w.y * 1024 + w.x];
}
float4 boundAt(int2 cell, uint level) {
    uint n = 1024u >> level;
    uint2 xy = asuint(cell) & (n - 1);
    return bounds[(1048576 - n * n) * 4 / 3 + xy.y * n + xy.x];
}

float AuthorRichCross(float2 a, float2 b) {
    return a.x * b.y - a.y * b.x;
}
struct AuthorRichPolygon {
    float2 points[12];
    uint count;
};
AuthorRichPolygon AuthorRichPolygonClip(AuthorRichPolygon inputPoly, float3 plane) {
    AuthorRichPolygon result = (AuthorRichPolygon)0;
    float2 a = inputPoly.points[inputPoly.count - 1];
    float ga = dot(plane.xy, a) + plane.z;
    for (uint i = 0; i < inputPoly.count; ++i) {
        float2 b = inputPoly.points[i];
        float gb = dot(plane.xy, b) + plane.z;
        if ((ga < 0 && gb > 0) || (ga > 0 && gb < 0))
            result.points[result.count++] = lerp(a, b, ga / (ga - gb));
        if (gb >= 0) result.points[result.count++] = b;
        a = b;
        ga = gb;
    }
    return result;
}
// Exact zeroth moment and centroid of the intersection of a box with
// x+y <= 1 in unit texel coordinates. Shared by the shader and CPU audit.
struct AuthorRichBoxResult {
    float x, y, area;
};

AuthorRichBoxResult AuthorRichBoxMoment(float x0, float y0, float x1, float y1) {
    AuthorRichBoxResult value = {0.0f, 0.0f, 0.0f};
    const float intercept = 1.0f - x0 - y0;
    const float w = min(x1 - x0, intercept);
    const float h = min(y1 - y0, intercept);
    if (w <= 0 || h <= 0) return value;

    // After trimming both positive axes to the intercept, only the upper
    // right is outside. Its isosceles triangle occupies at most half the box.
    const float tip = max(0.0f, w + h - intercept);
    const float removed = 0.5f * tip * tip;
    const float full = w * h;
    value.area = full - removed;
    value.x = x0 + (full * (0.5f * w) - removed * (w - tip / 3.0f)) / value.area;
    value.y = y0 + (full * (0.5f * h) - removed * (h - tip / 3.0f)) / value.area;
    return value;
}
// Clip the unit (0,0),(1,0),(0,1) face by one affine signed edge.
// The argument contains its original signed values at the three vertices.
// Exactly one or two vertices are negative. Zero belongs to the interior.
// Return the area and its centroid in local UV.
float3 AuthorRichSingleEdge(float3 g) {
    bool3 negative = g < 0;
    uint pivot = (negative.y == negative.z) ? 0u : ((negative.x == negative.z) ? 1u : 2u);
    float3 h = (pivot == 0) ? g : ((pivot == 1) ? g.yzx : g.zxy);
    // A is the unique vertex on its side of the edge. B and C follow
    // around the triangle. The intersections are A+t(B-A) and A+s(C-A).
    float2 inv = rcp(h.xx - h.yz);
    float2 ts = h.xx * inv;
    float twiceArea;
    float2 bc;
    if (h.x >= 0) {
        twiceArea = ts.x * ts.y;
        bc = ts / 3;
    } else {
        // Evaluate the small remaining area without subtracting two
        // almost equal areas when only a narrow strip near BC survives.
        float2 complement = -h.yz * inv;
        twiceArea = complement.x + ts.x * complement.y;
        if (twiceArea <= 0) return 0;
        bc = (1 + (ts.x * ts.y / twiceArea) * complement) / 3;
    }
    float wa = 1 - bc.x - bc.y;
    float2 uv = (pivot == 0) ? bc : ((pivot == 1) ? float2(wa, bc.x) : float2(bc.y, wa));
    return float3(0.5 * twiceArea, uv);
}
// All moments use the local UV frame of the *original* texel triangle.
struct RichVertex {
    float4 edges;
    float horizon, front;
    uint outside;
};

RichVertex RichEvaluate(Query q, float2 p) {
    float3 h = float3(p, sqrt(max(0.0, 1.0 - dot(p, p))));
    float3 ray = 2 * dot(q.view, h) * h - q.view;
    RichVertex v;
    v.edges = float4(dot(q.edge0, ray), dot(q.edge1, ray), dot(q.edge2, ray), dot(q.edge3, ray));
    v.horizon = ray.z;
    // Any nonzero direction satisfying the four inward, great-circle side
    // planes of a finite front-facing rectangle is already forward.
    v.front = 1;
    v.outside = (v.edges.x < 0 ? 1u : 0u) | (v.edges.y < 0 ? 2u : 0u) | (v.edges.z < 0 ? 4u : 0u) |
                (v.edges.w < 0 ? 8u : 0u) | (v.horizon < 0 ? 16u : 0u) | (v.front < 0 ? 32u : 0u);
    return v;
}

float RichEdge(RichVertex v, uint j) {
    if (j < 4) return v.edges[j];
    return j == 4 ? v.horizon : v.front;
}

// A closed face has x+y<=1. Its box intersection can be evaluated exactly
// without allocating a polygon. Returns (area, integral x, integral y).
float3 RichFootMoment(float2 lo, float2 hi) {
    if (all(lo == 0) && all(hi == 1)) return float3(0.5, 1.0 / 6.0, 1.0 / 6.0);
    AuthorRichBoxResult m = AuthorRichBoxMoment(lo.x, lo.y, hi.x, hi.y);
    return m.area * float3(1, m.x, m.y);
}

float3 RichLeaf(RichVertex a, RichVertex b, RichVertex c, float2 lo, float2 hi) {
    if ((a.outside & b.outside & c.outside) != 0 || any(lo >= hi) || lo.x + lo.y >= 1) return 0;
    uint mask = a.outside | b.outside | c.outside;
    if (mask == 0) return RichFootMoment(lo, hi);
    const bool whole = all(lo == 0) && all(hi == 1);
    if (whole && ((mask & (mask - 1)) == 0)) {
        const uint edge = firstbitlow(mask);
        float3 one = AuthorRichSingleEdge(float3(RichEdge(a, edge), RichEdge(b, edge), RichEdge(c, edge)));
        return one.x * float3(1, one.yz);
    }
    AuthorRichPolygon poly = (AuthorRichPolygon)0;
    if (whole) {
        poly.points[0] = 0;
        poly.points[1] = float2(1, 0);
        poly.points[2] = float2(0, 1);
        poly.count = 3;
    } else {
        poly.points[0] = lo;
        poly.points[1] = float2(hi.x, lo.y);
        poly.points[2] = hi;
        poly.points[3] = float2(lo.x, hi.y);
        poly.count = 4;
        if (hi.x + hi.y > 1) poly = AuthorRichPolygonClip(poly, float3(-1, -1, 1));
    }
    while (mask && poly.count >= 3) {
        uint edge = firstbitlow(mask);
        float g = RichEdge(a, edge);
        poly = AuthorRichPolygonClip(poly, float3(RichEdge(b, edge) - g, RichEdge(c, edge) - g, g));
        mask &= mask - 1;
    }
    if (poly.count < 3) return 0;
    float2 u = poly.points[0];
    float3 moment = 0;
    for (uint i = 1; i + 1 < poly.count; ++i) {
        float2 v = poly.points[i], w = poly.points[i + 1];
        float twiceArea = AuthorRichCross(v - u, w - u);
        moment += twiceArea * float3(1, u + v + w);
    }
    return moment.x > 0 ? moment * float3(0.5, 1.0 / 6.0, 1.0 / 6.0) : 0;
}

// For the lower face p0,p1,p2 are raw a,b,c. For the upper face they
// are d,c,b in the UV frame (x,y)=(1-u,1-v). Both use raw b as anchor.
void AuthorRichRegularize(float2 anchor, inout float2 p0, inout float2 p1, inout float2 p2, bool upper) {
    // Match the evaluation order of glint.h::area3(a,b,c) used for the
    // triangle's degeneracy decision. The upper face uses area3(b,c,d).
    precise float2 ab = upper ? p2 - p0 : p0 - p2;
    precise float2 ac = upper ? p1 - p0 : p1 - p2;
    precise float det = ab.x * ac.y - ab.y * ac.x;
    if (abs(det) >= 1e-6) return;
    p0 = anchor + float2(0, 0.0006204032394013997);
    float2 right = anchor + float2(0.000537284965911771, -0.00031020161970069985);
    float2 left = anchor + float2(-0.000537284965911771, -0.00031020161970069985);
    p1 = upper ? left : right;
    p2 = upper ? right : left;
}

float3 AuthorRichFresnel(float cosine, float3 eta, float3 extinction) {
    float cos2 = cosine * cosine, sin2 = max(0, 1 - cos2);
    float3 eta2 = eta * eta, k2 = extinction * extinction;
    float3 t = eta2 - k2 - sin2;
    float3 a2plusb2 = sqrt(t * t + 4 * eta2 * k2);
    float3 a = sqrt(max(0, 0.5 * (a2plusb2 + t)));
    float3 t1 = a2plusb2 + cos2, t2 = 2 * cosine * a;
    float3 rs = (t1 - t2) / (t1 + t2);
    float3 t3 = cos2 * a2plusb2 + sin2 * sin2, t4 = t2 * sin2;
    return 0.5 * rs * (1 + (t3 - t4) / (t3 + t4));
}

float AuthorRichG1(float z, float alpha) {
    // Equivalent to 2/(1+sqrt(1+alpha^2*tan^2(theta))), without tan^2.
    return 2 * z / (z + sqrt(z * z + alpha * alpha * max(0, 1 - z * z)));
}

float AuthorRichKernel(float2 deltaTex, float2 sigma) {
    float2 u = deltaTex / sigma;
    // The caller clips to [-sigma,+sigma]^2. As in Wu's source we retain
    // the Gaussian tails' omitted mass and do not renormalize the box.
    return (4.5 / 3.141592653589793) * exp(-4.5 * dot(u, u)) / (sigma.x * sigma.y);
}

float4 AuthorRichWeight(float3 view, float2 p, float2 deltaTex, float2 sigma, float3 eta, float3 extinction,
                        float alpha) {
    float3 h = float3(p, sqrt(max(0.0, 1.0 - dot(p, p))));
    float vh = dot(view, h);
    float rz = 2 * vh * h.z - view.z;
    float k = AuthorRichKernel(deltaTex, sigma);
    if (view.z <= 0 || vh <= 0 || rz <= 0 || h.z <= 0) return float4(0, 0, 0, k);
    float G = AuthorRichG1(view.z, alpha) * AuthorRichG1(rz, alpha);
    float3 F = AuthorRichFresnel(vh, eta, extinction);
    return k * float4(F * (G * vh / (view.z * h.z)), 1);
}

float4 AuthorRichShade(Query q, float2 origin, float2 du, float2 dv, float3 moments,
                       float2 centerMinusTexOrigin, float uvSign, float2 sigma, float3 eta,
                       float3 extinction, float alpha) {
    if (moments.x <= 0) return 0;
    float2 uv = moments.yz / moments.x;
    return moments.x * AuthorRichWeight(q.view, origin + uv.x * du + uv.y * dv,
                                        uvSign * uv - centerMinusTexOrigin, sigma, eta, extinction, alpha);
}
