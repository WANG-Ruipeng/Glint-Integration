#ifndef GLINT_REUSE_INCLUDED
#define GLINT_REUSE_INCLUDED

// Payload indexes a caller-owned light ID or UV record. Supply independent
// replacement variates in [0,1) and eligible, positive-weight fresh sources.
struct GlintReservoir {
    uint sampleIndex;
    uint count;
    float weightSum;
    float selectedTarget;
};

GlintReservoir GlintEmptyReservoir() {
    GlintReservoir reservoir = (GlintReservoir)0;
    return reservoir;
}

// Raw discrete draw: sourceWeight = 1 / p_source(light).
// Raw uniform UV draw: sourceWeight = 1.
// Reused initial reservoir: sourceWeight = GlintFinalWeight(source).
void GlintStreamSample(inout GlintReservoir reservoir, uint sampleIndex,
                       float receiverTarget, float sourceWeight, float uniformDraw) {
    float weight = receiverTarget * sourceWeight;
    reservoir.count++;
    reservoir.weightSum += weight;
    if (uniformDraw * reservoir.weightSum < weight) {
        reservoir.sampleIndex = sampleIndex;
        reservoir.selectedTarget = receiverTarget;
    }
}

float GlintFinalWeight(GlintReservoir reservoir) {
    if (reservoir.count == 0 || reservoir.selectedTarget <= 0.0) {
        return 0.0;
    }
    return (reservoir.weightSum / reservoir.count) / reservoir.selectedTarget;
}

#endif
