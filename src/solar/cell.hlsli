// Sec. 4.2. One bilinear vertex contributes a separable tent to adjacent cells.
#ifndef GLINT_SOLAR_CELL_INCLUDED
#define GLINT_SOLAR_CELL_INCLUDED

// Primitives of B(x) and x B(x), times B(y). Coordinates relative to the vertex.
float3 GlintTentFlux(float2 p)
{
    float q = saturate(1-abs(p.x));
    float u = .5*q*q;
    if (p.x > 0) u = 1-u;
    return saturate(1-abs(p.y))*float3(u, q*q*(q/3-.5), p.y*u);
}

float3 GlintTentEdge(float2 a, float2 b)
{
    float2 d = b-a;
    if (d.y == 0) return 0;
    float3 sum = 0;
    // Clip to each half of the tent in y, preserving edge orientation.
    [unroll] for (int row=-1; row<1; ++row) {
        float y0 = clamp(a.y, row, row+1);
        float y1 = clamp(b.y, row, row+1);
        if (y0 == y1) continue;
        float2 p = float2(a.x+d.x*((y0-a.y)/d.y), y0);
        float2 q = float2(a.x+d.x*((y1-a.y)/d.y), y1);
        if (abs(q.x-p.x)<.125) {
            sum += (y1-y0)*(GlintTentFlux(p)+4*GlintTentFlux((p+q)*.5)+GlintTentFlux(q))/6;
            continue;
        }
        // Between x knots the integrand has degree at most four.
        float lo = 0;
        [unroll] for (int k=0; k<4; ++k) {
            float knot = (q.x>p.x ? k-1 : 1-k);
            float hi = k==3 ? 1 : saturate((knot-p.x)/(q.x-p.x));
            float2 m = lerp(p,q,(lo+hi)*.5);
            float2 r = (q-p)*((hi-lo)*.38729833462);
            sum += (y1-y0)*(hi-lo)*(5*GlintTentFlux(m-r)+8*GlintTentFlux(m)+5*GlintTentFlux(m+r))/18;
            lo = hi;
        }
    }
    return sum;
}

// Grid-space mass and first moments of one vertex on a triangle.
// Sum over a triangulation of the clipped face, then multiply by the UV Jacobian.
float3 GlintTentMoments(float2 a, float2 b, float2 c, float2 vertex)
{
    a -= vertex; b -= vertex; c -= vertex;
    float3 m = GlintTentEdge(a,b)+GlintTentEdge(b,c)+GlintTentEdge(c,a);
    m *= sign((b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x));
    return m.x>0 ? float3(m.x,m.yz+vertex*m.x) : 0;
}
#endif
