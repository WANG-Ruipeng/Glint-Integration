// One byte per cluster, interleaving clusters k+32*i in a uint.
#ifndef GLINT_PACKED_ATLAS_INCLUDED
#define GLINT_PACKED_ATLAS_INCLUDED
struct Header { float peak; float2 extent; float2 center; };
StructuredBuffer<Header> headers : register(t0);
StructuredBuffer<uint> codes : register(t1);
StructuredBuffer<uint> book : register(t2);

float4 GlintWeights(float sigma, float f)
{
    // Inverse Gram matrix for four unit-spaced Gaussian filters (sigma = .7).
    const float4x4 inv = float4x4(
         1.88536695,-1.68698526, 1.01282047,-.40799932,
        -1.68698526, 3.30655227,-2.37405743, 1.01282047,
         1.01282047,-2.37405743, 3.30655227,-1.68698526,
         -.40799932, 1.01282047,-1.68698526, 1.88536695);
    float4 ones = float4(1,1,1,1);
    float variance = .49+sigma*sigma;
    float4 d = f-float4(-1,0,1,2);
    float4 w = mul(inv, .7*sqrt(2/variance)*exp(-.5*d*d/variance));
    float4 v = mul(inv,ones);
    return w+v*((1-dot(w,ones))/dot(v,ones));
}

// Normalized UV, three-sigma half-widths in 1/1024 texture periods.
float3 GlintFootprint(float2 uv, float2 widths, uint grid, uint k)
{
    // Prefix sums of (width*height) in units of the coarsest layer's size.
    static const uint starts[25] = {0,0,0,0,32,0,0,48,80,96,0,104,136,152,160,164,196,212,220,224,226,242,250,254,256};
    float2 ell = log2(max(1,widths*(float(grid)/(2.05*1024))));
    uint2 level = min(4u,uint2(ell));
    if (level.x+level.y<3) {
        uint a = (uint)clamp(floor((4+ell.x-ell.y)*.5),0,3);
        level = uint2(a,3-a);
    }
    uint2 size = uint2(grid,grid)>>level;
    uint first = starts[5*level.y+level.x]*((grid*grid)>>8);
    float2 pos = frac(uv)*size-.5;
    int2 origin = int2(floor(pos))-1;
    float2 sigma = widths*size/(3*1024.);
    float4 wx = GlintWeights(sigma.x,frac(pos.x)), wy = GlintWeights(sigma.y,frac(pos.y));
    float3 sums = 0;
    [unroll] for (int j=0;j<4;++j)
        [unroll] for (int i=0;i<4;++i) {
            uint2 p = uint2(origin+int2(i,j))&(size-1);
            uint site = first+p.y*size.x+p.x;
            uint index = (codes[32*site+k%32]>>(8*(k/32)))&255;
            uint code = book[index];
            float a = (code&65535)/65535.;
            float2 d = float2((code>>16)&255,code>>24)/127.-1.;
            sums += wx[i]*wy[j]*(a*a)*float3(1,d);
        }
    Header h = headers[k];
    float2 offset = clamp(sums.yz/max(sums.x,1e-20),-1.,1.)*h.extent;
    return float3(h.peak*max(0,sums.x),h.center+offset);
}
#endif
