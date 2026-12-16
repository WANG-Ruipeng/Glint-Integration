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

// The local endpoint was selected proportional to its RGB L1 mass.
// Multiply by the cell visit count / K when using several visibility tests.
float3 GlintVisible(float3 hit, float3 panel, float q, bool visible) {
    float alpha = hit.r + hit.g + hit.b;
    if (!visible || alpha <= 0 || q <= 0) return 0;
    return hit * ((panel.r + panel.g + panel.b) / (q * alpha));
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
