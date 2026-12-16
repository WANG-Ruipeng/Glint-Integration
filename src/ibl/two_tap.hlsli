// Distributed HDR IBL using a footprint-local parent centroid and its covariance.
#ifndef GLINT_TWO_TAP_INCLUDED
#define GLINT_TWO_TAP_INCLUDED
#include "packed.hlsli"

struct GlintFrame {
    float3 tangent;
    float3 bitangent;
    float3 normal;
};

float3 GlintToEnvironment(GlintFrame frame, float3 local)
{
    return local.x*frame.tangent + local.y*frame.bitangent + local.z*frame.normal;
}

void GlintCubeBasis(float3 dir, out float3 u, out float3 v, out float3 forward)
{
    float3 mag = abs(dir);
    if (mag.x >= mag.y && mag.x >= mag.z) {
        float s = sign(dir.x);
        u=float3(0,0,-s); v=float3(0,-1,0); forward=float3(s,0,0);
    } else if (mag.y >= mag.z) {
        float s = sign(dir.y);
        u=float3(1,0,0); v=float3(0,0,s); forward=float3(0,s,0);
    } else {
        float s = sign(dir.z);
        u=float3(s,0,0); v=float3(0,-1,0); forward=float3(0,0,s);
    }
}

static const float3 GlintLuma = float3(.2126,.7152,.0722);

float4 GlintVarianceLookup(TextureCube<float4> env, SamplerState bilinear,
                           float3 direction, float variance, uint mipCount, out float dy)
{
    float maxWidth = exp2(float(mipCount-1));
    float widthSq = min(maxWidth*maxWidth, 1.0 + 12.0*max(variance, 0.0));
    float lod = floor(0.5*log2(widthSq));
    float blend = saturate((widthSq*exp2(-2.0*lod) - 1.0)/3.0);
    float4 a = env.SampleLevel(bilinear, direction, lod);
    float4 b = env.SampleLevel(bilinear, direction, min(lod+1.0, float(mipCount-1)));
    dy = dot(b.rgb-a.rgb, GlintLuma);
    return lerp(a,b,blend);
}

// view points toward the viewer in the local tangent frame and must be normalized.
// sampleCosines = (view dot half, light.z, half.z); use these for the optical factor.
float3 GlintRadiance(TextureCube<float4> env, SamplerState bilinear, uint faceSize,
                           uint mipCount, GlintFrame frame, float3 view, float2 q,
                           float3 covariance, bool child, out float3 sampleCosines,
                           out float contrast, inout float3 metric)
{
    contrast = 0;
    float3 halfVector = float3(q, sqrt(saturate(1.0-dot(q,q))));
    float vh = dot(view, halfVector);
    float3 light = 2.0*vh*halfVector - view;
    sampleCosines = float3(vh, light.z, halfVector.z);
    if (view.z <= 0.0 || any(sampleCosines <= 0.0))
        return 0;

    float3 direction = GlintToEnvironment(frame, light);
    float dm, dp;
    if (child)
        return GlintVarianceLookup(env,bilinear,direction,dot(metric,covariance),mipCount,dm).rgb;
    float3 du = float3(1,0,-q.x/halfVector.z);
    float3 dv = float3(0,1,-q.y/halfVector.z);
    float3 drx = GlintToEnvironment(frame, 2.0*(dot(view,du)*halfVector + vh*du));
    float3 dry = GlintToEnvironment(frame, 2.0*(dot(view,dv)*halfVector + vh*dv));
    float3 u, v, forward;
    GlintCubeBasis(direction, u, v, forward);
    float den = dot(direction, forward);
    float scale = 0.5*float(faceSize);
    float3 gradU = (u - forward*(dot(direction,u)/den)) * (scale/den);
    float3 gradV = (v - forward*(dot(direction,v)/den)) * (scale/den);
    float2 jx = float2(dot(gradU,drx), dot(gradU,dry));
    float2 jy = float2(dot(gradV,drx), dot(gradV,dry));
    float2 covX = float2(dot(covariance.xy,jx), dot(covariance.yz,jx));
    float2 covY = float2(dot(covariance.xy,jy), dot(covariance.yz,jy));
    float xx = dot(jx,covX), xy = dot(jy,covX), yy = dot(jy,covY);
    float2 a0 = float2(jx.x,jy.x), a1 = float2(jx.y,jy.y);
    metric = float3(.5*dot(a0,a0),dot(a0,a1),.5*dot(a1,a1));
    float2 grad = float2(dot(view,du),dot(view,dv))/vh - float2(du.z,dv.z)/halfVector.z;
    float3 center = direction + (dot(grad,covX)*u + dot(grad,covY)*v)*(den/scale);
    float gap = length(float2(xx-yy, 2.0*xy));
    float2 major = xx >= yy ? float2(gap+xx-yy, 2.0*xy)
                            : float2(2.0*xy, gap+yy-xx);
    major = gap > 0.0 ? normalize(major) : float2(1,0);
    float3 delta = (major.x*u + major.y*v)*(sqrt(gap)*den/scale);
    float minor = max(0.0, 0.5*(xx+yy-gap));
    float4 a = GlintVarianceLookup(env,bilinear,center-delta,minor,mipCount,dm);
    float4 b = GlintVarianceLookup(env,bilinear,center+delta,minor,mipCount,dp);
    float4 avg = 0.5*(a+b);
    float y = dot(avg.rgb,GlintLuma);
    contrast = max(0.0, avg.a-y*y)*(dm*dm+dp*dp);
    return avg.rgb;
}
#endif
