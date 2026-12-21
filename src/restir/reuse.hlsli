#ifndef GLINT_REUSE_INCLUDED
#define GLINT_REUSE_INCLUDED

// Build a normalized probability table from 16 unoccluded RGB integrals.
void GlintPanelPMF(float3 bins[16], out float q[16]) {
    float sum = 0;
    [unroll] for (uint i = 0; i < 16; ++i) {
        q[i] = length(bins[i]);
        sum += q[i];
    }
    [unroll] for (uint j = 0; j < 16; ++j)
        q[j] = sum > 0 ? q[j] / sum : 1.0 / 16;
}

// Keep (ID, source-table address) together through unit-target source
// selection. Call once after spatial reuse with two fresh draws in [0,1).
uint GlintReceive(uint id, float src[16], float dst[16], float2 draws) {
    if (draws.x * src[id] < dst[id]) return id;
    float total = 0;
    [unroll] for (uint j = 0; j < 16; ++j)
        total += max(0., dst[j] - src[j]);
    float threshold = total * draws.y, partial = 0;
    uint last = id;
    [unroll] for (uint k = 0; k < 16; ++k) {
        float deficit = dst[k] - src[k];
        if (deficit > 0) {
            last = k;
            partial += deficit;
            if (partial > threshold) return k;
        }
    }
    return last;  // Rounded to the upper endpoint of the final interval.
}

// Each emitter supplies its unit RGB and its rank in a precomputed short tour.
// Panel centers are measured in pitches. Use the enclosing disk in those units.
float GlintSpread(uint4 ids, float4 widths, float3 color[16], float radius, uint k) {
    float score = 0;
    for (uint i = 0; i < k; ++i)
        for (uint j = i + 1; j < k; ++j) {
            uint a = ids[i], b = ids[j];
            float2 span = float2(a%4, a/4) - float2(b%4, b/4);
            float gap = length(span) / (3.14159265 * radius);
            score += widths[i]*widths[j]*(1 - (1-gap)*dot(color[a], color[b]));
        }
    return score;
}

// The panel CDF and stratum boundaries depend only on the local table.
// Retain u exactly, including when floating-point interpolation rounds upward.
uint4 GlintVisits(float q[16], uint order[16], float3 color[16], float radius,
                  uint winner, float draw, float brightness, bool adaptive,
                  out float4 widths) {
    float rate = 16*brightness/(1+brightness);
    uint k = adaptive ? 1u+uint(rate>2)+uint(rate>6)+uint(rate>12) : 4u;
    float edge[17];
    edge[0] = 0;
    uint index = 0;
    for (uint t = 0; t < 16; ++t) {
        edge[t+1] = edge[t] + q[order[t]];
        if (order[t] == winner) index = t;
    }
    float total = edge[16];
    for (uint e = 1; e <= 16; ++e) edge[e] /= total;
    float4 low = min(1., float4(0,1,2,3) / float(k));
    // Move outer cuts first. Equal colors give zero derivative.
    for (uint step = 1; step < k; ++step) {
        uint i = k == 4 && step > 1 ? 5-step : step;
        float x = low[i-1], t = low[i], y = i < 3 ? low[i+1] : 1.;
        uint j = 0;
        while (j < 15 && edge[j+1] <= t) ++j;
        if (edge[j] == t) continue;
        float slope = 0;
        for (uint h = 0; h < 16; ++h) {
            float a = max(0., min(edge[h+1], t)-max(edge[h], x));
            float b = max(0., min(edge[h+1], y)-max(edge[h], t));
            float contrast = 1.-dot(color[order[j]], color[order[h]]);
            if (contrast > 1e-6) slope += (a-b)*contrast;
        }
        if (slope > 0) low[i] = max(edge[j], .5*(x+t));
        if (slope < 0) low[i] = min(edge[j+1], .5*(t+y));
    }
    float4 high = float4(low.yzw, 1.);
    widths = high - low;
    float u = min(lerp(edge[index],edge[index+1],draw), asfloat(asuint(edge[index+1])-1u));
    uint own = uint(u>=low.y)+uint(u>=low.z)+uint(u>=low.w);
    float xi = clamp((u-low[own])/widths[own], 0., asfloat(0x3f7fffff));
    uint4 ids[2];
    for (uint h = 0; h < (adaptive ? 2u : 1u); ++h) {
        float phase = adaptive ? .5*(h+frac(2*xi)) : xi;
        float4 pos = min(low+widths*phase, asfloat(asuint(high)-1u));
        if (!adaptive || h == uint(xi>=.5)) pos[own] = u;
        ids[h] = 0u;
        for (uint j = 0; j < 16; ++j)
            ids[h] += uint4(pos>=edge[j]) * uint4(pos<edge[j+1]) * order[j];
    }
    if (!adaptive) return ids[0];

    // Each complementary pair is scored once, independent of the winner.
    float best = -1;
    uint4 take = 0;
    for (uint mask = 0; mask < (1u<<k); mask += 2) {
        uint4 bits = (mask >> uint4(0,1,2,3)) & 1u;
        uint4 a = (1u-bits)*ids[0]+bits*ids[1];
        uint4 b = bits*ids[0]+(1u-bits)*ids[1];
        float score = GlintSpread(a,widths,color,radius,k)+GlintSpread(b,widths,color,radius,k);
        if (score > best) { best = score; take = bits; }
    }
    take ^= take[own] ^ uint(xi>=.5);
    return (1u-take)*ids[0] + take*ids[1];
}

// Each local hit is drawn by RGB L1 mass. Multiply by m_j/n_j on every visit.
float3 GlintVisible(float3 hit, float3 panel, float q, float width, bool visible) {
    float alpha = hit.r + hit.g + hit.b;
    if (!visible || alpha <= 0 || q <= 0) return 0;
    return hit * (width * (panel.r + panel.g + panel.b) / (q * alpha));
}

// Each imported sky contribution is re-evaluated locally, then multiplied
// by mean(sourceScore) / selectedScore before adding it to importedSum.
float GlintSkyScore(float3 rgb) {
    return max(.01, dot(rgb, float3(.2126, .7152, .0722)));
}

float3 GlintWithSun(float3 localSum, float3 importedSum, uint imports, float3 sun) {
    return (localSum + importedSum) / (256 + imports) + sun;
}

#endif
