// Exact bilinear radiance integral in local chart area for one material
// triangle clipped to a unit HDR cell. The caller supplies chart transforms,
// the area Jacobian, footprint density and optical response.
#ifndef GLINT_SOLAR_CELL_INCLUDED
#define GLINT_SOLAR_CELL_INCLUDED
float GlintCross2(float2 a, float2 b) { return a.x*b.y-a.y*b.x; }

bool GlintKeep(float value, float slope, inout float lo, inout float hi, bool open)
{
    if (abs(slope)<1e-12) return open ? value>0 : value>=0;
    float root = -value/slope;
    if (slope>0) lo=max(lo,root);
    else hi=min(hi,root);
    return lo<hi;
}

float4 GlintEdgeMoments(float2 a, float2 b)
{
    float xy = (2*a.x*a.y+a.x*b.y+b.x*a.y+2*b.x*b.y)/24;
    return GlintCross2(a,b)*float4(0.5,(a+b)/6,xy);
}

float4 GlintMaterialEdge(float2 a, float2 b)
{
    float2 d=b-a;
    float lo=0, hi=1;
    if (!GlintKeep(a.x,d.x,lo,hi,false) || !GlintKeep(1-a.x,-d.x,lo,hi,false) ||
        !GlintKeep(a.y,d.y,lo,hi,false) || !GlintKeep(1-a.y,-d.y,lo,hi,false)) return 0;
    return GlintEdgeMoments(saturate(a+lo*d),saturate(a+hi*d));
}

float4 GlintCellEdge(float2 p, float2 d, float2 a, float2 b, float2 c)
{
    float lo=0, hi=1;
    // A coincident segment belongs to the material triangle.
    if (!GlintKeep(GlintCross2(b-a,p-a),GlintCross2(b-a,d),lo,hi,true) ||
        !GlintKeep(GlintCross2(c-b,p-b),GlintCross2(c-b,d),lo,hi,true) ||
        !GlintKeep(GlintCross2(a-c,p-c),GlintCross2(a-c,d),lo,hi,true)) return 0;
    return GlintEdgeMoments(p+lo*d,p+hi*d);
}

float4 GlintCellMoments(float2 a, float2 b, float2 c)
{
    float det=GlintCross2(b-a,c-a);
    if (abs(det)<1e-9) return 0;
    if (det<0) { float2 swap=b; b=c; c=swap; }
    float4 m=GlintMaterialEdge(a,b)+GlintMaterialEdge(b,c)+GlintMaterialEdge(c,a);
    // The bottom and left edges through the origin contribute zero.
    return m+GlintCellEdge(float2(1,0),float2(0,1),a,b,c)
            +GlintCellEdge(float2(1,1),float2(-1,0),a,b,c);
}

float3 GlintSolarRGB(float4 m, float3 c00, float3 c10, float3 c01, float3 c11)
{
    return c00*m.x+(c10-c00)*m.y+(c01-c00)*m.z+(c00-c10-c01+c11)*m.w;
}
#endif
