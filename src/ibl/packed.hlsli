// Bind the words, layers and supports arrays from pack.py as the three buffers.
// Layer descriptor = (site offset, width, height, unused). UV is normalized.
#ifndef GLINT_PACKED_ATLAS_INCLUDED
#define GLINT_PACKED_ATLAS_INCLUDED
float3 GlintRecord(StructuredBuffer<uint> words, uint site, uint k, uint padded)
{
    uint pair = 5 * padded + 2 * (site * (padded / 4) + k / 4);
    uint shift = (k % 4) * 8;
    uint m = (words[pair] >> shift) & 255;
    uint c = (words[pair+1] >> shift) & 255;
    int2 d = int2(c & 15, c >> 4) - 7;
    uint h = 5*k;
    float mass = (m*m) * asfloat(words[h]);
    float2 offset = (d*abs(d)) * asfloat(uint2(words[h+1], words[h+2]));
    return float3(mass, mass*offset);
}

float3 GlintLayer(StructuredBuffer<uint> words, uint4 layer, float2 uv, uint k, uint padded)
{
    uint2 size = layer.yz;
    float2 pos = frac(uv)*size - 0.5;
    uint2 a = uint2(int2(floor(pos)) + int2(size)) % size;
    uint2 b = (a+1) % size;
    float2 t = frac(pos);
    float3 lo = lerp(GlintRecord(words, layer.x + a.y*size.x+a.x, k, padded),
                     GlintRecord(words, layer.x + a.y*size.x+b.x, k, padded), t.x);
    float3 hi = lerp(GlintRecord(words, layer.x + b.y*size.x+a.x, k, padded),
                     GlintRecord(words, layer.x + b.y*size.x+b.x, k, padded), t.x);
    return lerp(lo, hi, t.y);
}

void GlintLevels(StructuredBuffer<float> supports, uint count, float width,
                 out uint lo, out uint hi, out float t)
{
    lo = 0;
    while (lo+1 < count && width >= supports[lo+1]) ++lo;
    hi = min(lo+1, count-1);
    t = hi == lo ? 0 : saturate((width-supports[lo])/(supports[hi]-supports[lo]));
}

// Returns (raw mass, local centroid X, local centroid Y). Accumulate parents
// then normalize the sum to the retained Gaussian mass, erf(3/sqrt(2))^2.
float3 GlintFootprint(StructuredBuffer<uint> words, StructuredBuffer<uint4> layers,
                      StructuredBuffer<float> supports, uint count, float2 uv,
                      float2 halfWidths, uint k, uint padded)
{
    uint x0,x1,y0,y1;
    float tx,ty;
    GlintLevels(supports, count, halfWidths.x, x0, x1, tx);
    GlintLevels(supports, count, halfWidths.y, y0, y1, ty);
    // The diagonal belongs to the scale cell. Each vertex reads four spatial nodes.
    bool upper = ((x0+y0)&1) != 0;
    bool fx = upper ? tx>ty : tx+ty>1;
    bool fy = upper ? !fx : fx;
    float2 t = float2(fx ? 1-tx : tx, fy ? 1-ty : ty);
    uint a = fx ? x1 : x0, b = fy ? y1 : y0;
    uint c = fx ? x0 : x1, d = fy ? y0 : y1;
    float3 rec = (1-t.x-t.y)*GlintLayer(words,layers[b*count+a],uv,k,padded)
                        + t.x*GlintLayer(words,layers[b*count+c],uv,k,padded)
                        + t.y*GlintLayer(words,layers[d*count+a],uv,k,padded);
    float2 mean = asfloat(uint2(words[5*k+3],words[5*k+4]));
    return float3(rec.x, mean+rec.yz/max(1e-20,rec.x));
}
#endif
