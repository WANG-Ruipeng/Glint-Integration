#include "rectangle.hlsli"

// Dispatch one group. Output holds (Gaussian mass, projected mean normal.xy,
// success flag). faceInput contains the three (u,v,nx,ny) rows of one face.
StructuredBuffer<float4> faceInput : register(t0);
RWStructuredBuffer<float4> result : register(u0);

[numthreads(1, 1, 1)]
void main()
{
    GlintAreaContour contour;
    bool valid = GlintAreaBuildContour(float3(0, 0, 2), float3(.5, 0, 0),
        float3(0, .25, 0), float3(0, 0, 1), contour);
    float4 face[3] = {faceInput[0], faceInput[1], faceInput[2]};
    float mass = 0;
    float2 mean = 0;
    if (valid) valid = GlintAreaFaceMass(contour, face, float2(.4, .4),
                                         float2(.5, .5), mass, mean);
    result[0] = float4(mass, mean, valid ? 1 : 0);
}
