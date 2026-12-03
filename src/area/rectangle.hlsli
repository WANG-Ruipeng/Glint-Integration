// Six-chord, per-face first pass. Supply positions and view in the local
// tangent frame; each UV vertex carries its affine projected normal in zw.
#ifndef GLINT_RECTANGLE_HLSLI
#define GLINT_RECTANGLE_HLSLI

struct GlintAreaContour
{
    float2 vertex[6];
    float2 center;
    bool convex;
};

float GlintAreaCross(float2 a, float2 b)
{
    return a.x * b.y - a.y * b.x;
}

float2 GlintAreaProject(float3 position, float3 view)
{
    return normalize(normalize(position) + view).xy;
}

// The rectangle is two-sided. The caller may apply a one-sided emitter test.
bool GlintAreaBuildContour(float3 center, float3 halfU, float3 halfV, float3 view,
                           out GlintAreaContour contour)
{
    contour = (GlintAreaContour)0;
    if (view.z <= 0 || center.z <= abs(halfU.z) + abs(halfV.z)) return false;
    view = normalize(view);
    contour.center = GlintAreaProject(center, view);

    float3 corner = center - halfU - halfV;
    float3 boundary[6] = {corner, center - halfV, center + halfU - halfV,
                          center + halfU + halfV, center + halfV, center - halfU + halfV};
    float2 normals[6], projected[6];
    float shifts[6];
    [unroll] for (uint i = 0; i < 6; ++i)
        projected[i] = GlintAreaProject(boundary[i], view);
    [unroll] for (uint edge = 0; edge < 6; ++edge)
    {
        uint next = (edge + 1) % 6;
        float2 delta = projected[next] - projected[edge];
        if (dot(delta, delta) < 1e-16) return false;
        normals[edge] = normalize(float2(-delta.y, delta.x));
        float2 mid = GlintAreaProject(0.5 * (boundary[edge] + boundary[next]), view);
        shifts[edge] = (2.0 / 3.0) * dot(normals[edge], mid - projected[edge]);
    }

    // Solve for displacement relative to the shared endpoint, keeping the
    // small correction separate from large projected-normal coordinates.
    [unroll] for (uint j = 0; j < 6; ++j)
    {
        uint prev = (j + 5) % 6;
        float2 a = normals[prev], b = normals[j];
        float det = GlintAreaCross(a, b);
        if (abs(det) < 1e-6) return false;
        float2 perpendicularB = float2(b.y, -b.x);
        float2 perpendicularA = float2(a.y, -a.x);
        float2 shift = (shifts[prev] * perpendicularB - shifts[j] * perpendicularA) / det;
        contour.vertex[j] = projected[j] + shift;
    }
    if (GlintAreaCross(contour.vertex[0] - contour.center, contour.vertex[1] - contour.center) < 0)
    {
        [unroll] for (uint k = 0; k < 3; ++k)
        {
            float2 saved = contour.vertex[k];
            contour.vertex[k] = contour.vertex[5-k];
            contour.vertex[5-k] = saved;
        }
    }
    contour.convex = true;
    [unroll] for (uint side = 0; side < 6; ++side)
    {
        float2 a = contour.vertex[side], b = contour.vertex[(side + 1) % 6];
        if (GlintAreaCross(a - contour.center, b - contour.center) <= 0) return false;
        float2 c = contour.vertex[(side + 2) % 6];
        if (GlintAreaCross(b - a, c - b) < 0) contour.convex = false;
    }
    return true;
}

struct GlintAreaPiece
{
    // A triangle clipped against four footprint and six light edges has
    // at most 13 vertices. Each vertex stores (u, v, projected nx, ny).
    float4 vertex[13];
    uint count;
};

void GlintAreaClip(inout GlintAreaPiece piece, float4 plane, float offset)
{
    if (piece.count == 0) return;
    GlintAreaPiece result = (GlintAreaPiece)0;
    float4 last = piece.vertex[piece.count - 1];
    float dLast = dot(plane, last) + offset;
    [loop] for (uint i = 0; i < piece.count; ++i)
    {
        float4 current = piece.vertex[i];
        float d = dot(plane, current) + offset;
        if ((d < 0 && dLast > 0) || (d > 0 && dLast < 0))
            result.vertex[result.count++] = lerp(last, current, dLast / (dLast - d));
        if (d >= 0) result.vertex[result.count++] = current;
        last = current;
        dLast = d;
    }
    piece = result;
}

void GlintAreaClipNormalEdge(inout GlintAreaPiece piece, float2 a, float2 b)
{
    float2 normal = float2(a.y - b.y, b.x - a.x);
    GlintAreaClip(piece, float4(0, 0, normal), -dot(normal, a));
}

void GlintAreaAccumulate(GlintAreaPiece piece, inout float area, inout float4 first)
{
    float4 a = piece.vertex[0];
    [loop] for (uint i = 1; i + 1 < piece.count; ++i)
    {
        float4 b = piece.vertex[i], c = piece.vertex[i + 1];
        float weight = 0.5 * abs(GlintAreaCross(b.xy - a.xy, c.xy - a.xy));
        area += weight;
        first += weight * (a + b + c) / 3.0;
    }
}

// True with zero mass means an empty overlap. False requests a caller
// fallback (invalid footprint or a degenerate normal chart on a concave light).
bool GlintAreaFaceMass(GlintAreaContour contour, float4 tri[3], float2 centerUV,
                       float2 halfExtent, out float mass, out float2 meanNormal)
{
    mass = 0;
    meanNormal = 0;
    if (any(halfExtent <= 0)) return false;
    GlintAreaPiece face = (GlintAreaPiece)0;
    face.count = 3;
    [unroll] for (uint i = 0; i < 3; ++i) face.vertex[i] = tri[i];
    GlintAreaClip(face, float4(1, 0, 0, 0), halfExtent.x - centerUV.x);
    GlintAreaClip(face, float4(-1, 0, 0, 0), halfExtent.x + centerUV.x);
    GlintAreaClip(face, float4(0, 1, 0, 0), halfExtent.y - centerUV.y);
    GlintAreaClip(face, float4(0, -1, 0, 0), halfExtent.y + centerUV.y);
    float area = 0;
    float4 first = 0;
    if (contour.convex)
    {
        [loop] for (uint j = 0; j < 6; ++j)
            GlintAreaClipNormalEdge(face, contour.vertex[j], contour.vertex[(j + 1) % 6]);
        GlintAreaAccumulate(face, area, first);
    }
    else
    {
        if (abs(GlintAreaCross(tri[1].zw - tri[0].zw, tri[2].zw - tri[0].zw)) < 1e-10)
            return false;
        [loop] for (uint j = 0; j < 6; ++j)
        {
            GlintAreaPiece wedge = face;
            float2 a = contour.vertex[j], b = contour.vertex[(j + 1) % 6];
            GlintAreaClipNormalEdge(wedge, contour.center, a);
            GlintAreaClipNormalEdge(wedge, a, b);
            GlintAreaClipNormalEdge(wedge, b, contour.center);
            GlintAreaAccumulate(wedge, area, first);
        }
    }
    if (area > 0)
    {
        float4 meanVertex = first / area;
        float2 delta = (meanVertex.xy - centerUV) / halfExtent;
        mass = (4.5 / 3.14159265359) * exp(-4.5 * dot(delta, delta))
               * area / (halfExtent.x * halfExtent.y);
        meanNormal = meanVertex.zw;
    }
    return true;
}

#endif
