// Single-probe integration example. Dispatch(1,1,1) for the supplied constants.
#include "two_tap.hlsli"
StructuredBuffer<uint> atlasWords : register(t0);
StructuredBuffer<uint4> atlasLayers : register(t1);
StructuredBuffer<float> widthSupports : register(t2);
StructuredBuffer<float3> covariances : register(t3);
TextureCube<float4> environmentMap : register(t4);
SamplerState bilinear : register(s0);
RWStructuredBuffer<float4> output : register(u0);

cbuffer Probe : register(b0) {
    uint parents, paddedParents, supportCount, reserved;
    float2 normalizedUV, halfWidths;
    float3 localView; float roughness;
    float3 tangent; float padT;
    float3 bitangent; float padB;
    float3 normal; float padN;
};

float SmithG1(float cosine)
{
    float radicand = cosine*cosine + roughness*roughness*saturate(1.0-cosine*cosine);
    return 2.0*cosine / (cosine + sqrt(radicand));
}

[numthreads(1,1,1)]
void main()
{
    GlintFrame frame = {tangent, bitangent, normal};
    uint faceSize, height, mipCount;
    environmentMap.GetDimensions(0, faceSize, height, mipCount);
    float3 view = normalize(localView);
    float3 sum = 0;
    float totalMass = 0;
    for (uint k = 0; k < parents; ++k) {
        float3 rec = GlintFootprint(atlasWords,atlasLayers,widthSupports,supportCount,
                                    normalizedUV,halfWidths,k,paddedParents);
        totalMass += rec.x;
        if (rec.x <= 0.0) continue;
        float3 cosines;
        float3 incoming = GlintParentRadiance(environmentMap,bilinear,faceSize,mipCount,
                                              frame,view,rec.yz,covariances[k],cosines);
        if (view.z <= 0.0 || any(cosines <= 0.0)) continue;
        // Unit Fresnel. A host material can supply RGB Fresnel at cosines.x.
        float optical = SmithG1(view.z)*SmithG1(cosines.y)*cosines.x/(view.z*cosines.z);
        sum += rec.x*optical*incoming;
    }
    output[0] = float4(sum*(0.9946076968/max(totalMass,1e-20)), totalMass);
}
