// Serial IGFQ reference. Dispatch(1,1,1) with one query in Probe.
#include "two_tap.hlsli"
StructuredBuffer<uint> atlasWords : register(t0);
StructuredBuffer<uint4> atlasLayers : register(t1);
StructuredBuffer<float> widthSupports : register(t2);
StructuredBuffer<float3> covariances : register(t3);
TextureCube<float4> environmentMap : register(t4);
// Pack symmetric 2x2 matrices as (xx,xy,yy).
struct Child { float probability; float2 delta; float3 covariance; };
struct Tilt { float3 inverseF; float radius2; float3 between; };
StructuredBuffer<Child> subclusters : register(t5);
StructuredBuffer<Tilt> tilts : register(t6);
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

float3 Aluminium(float c)
{
    float3 n = float3(1.65700097,.88012516,.52108439);
    float3 k = float3(9.22131490,6.26778707,4.83566175);
    float s2 = saturate(1-c*c);
    float3 t = n*n-k*k-s2;
    float3 a2b2 = sqrt(t*t+4*n*n*k*k);
    float3 d = 2*c*sqrt(max(0,.5*(a2b2+t)));
    float3 u = a2b2+c*c, v = c*c*a2b2+s2*s2;
    return .5*(u-d)/(u+d)*(1+(v-d*s2)/(v+d*s2));
}

float3 Contribution(GlintFrame frame, float3 view, uint size, uint mips, float mass,
                    float2 q, float3 cov, bool child, out float score, inout float3 metric)
{
    score = -1;
    if (mass <= 0) return 0;
    float3 c;
    float contrast;
    float3 light = GlintRadiance(environmentMap,bilinear,size,mips,frame,view,
                                  q,cov,child,c,contrast,metric);
    if (view.z <= 0.0 || any(c <= 0.0)) return 0;
    float3 gain = mass*Aluminium(c.x)*SmithG1(view.z)*SmithG1(c.y)*c.x/(view.z*c.z);
    float norm2 = dot(gain,gain);
    score = norm2*norm2*contrast;
    return gain*light;
}

float2 Multiply(float3 A, float2 v)
{
    return float2(dot(A.xy,v), dot(A.yz,v));
}

struct Winner { float score; uint k; float3 rec; float3 rgb; float3 metric; };

[numthreads(1,1,1)]
void main()
{
    GlintFrame frame = {tangent, bitangent, normal};
    uint size, height, mips;
    environmentMap.GetDimensions(0, size, height, mips);
    float3 view = normalize(localView);
    float3 sum = 0;
    float totalMass = 0;
    Winner best[16];
    [unroll] for (uint i=0; i<16; ++i) {
        best[i] = (Winner)0;
        best[i].score = -1;
    }
    for (uint k=0; k<parents; ++k) {
        float3 rec = GlintFootprint(atlasWords,atlasLayers,widthSupports,supportCount,
                                    normalizedUV,halfWidths,k,paddedParents);
        totalMass += rec.x;
        float score; float3 metric = 0;
        float3 rgb = Contribution(frame,view,size,mips,rec.x,rec.yz,covariances[k],false,score,metric);
        sum += rgb;
        uint group = (k%32)/2;
        if (score > best[group].score) {
            Winner w = {score,k,rec,rgb,metric};
            best[group] = w;
        }
    }
    for (uint rank=0; rank<8; ++rank) {
        uint index = 0;
        [unroll] for (uint j=1; j<16; ++j)
            if (best[j].score > best[index].score) index = j;
        Winner w = best[index];
        if (w.score < 0) break;
        best[index].score = -1;
        uint base = 5*w.k;
        float2 mean = asfloat(uint2(atlasWords[base+3],atlasWords[base+4]));
        float2 z = w.rec.yz-mean;
        Tilt tilt = tilts[w.k];
        float2 t = Multiply(tilt.inverseF,z);
        t *= rsqrt(max(1,tilt.radius2*dot(z,t)));
        float2 center = w.rec.yz-Multiply(tilt.between,t);
        float3 fine = 0;
        for (uint j=0; j<8; ++j) {
            Child ch = subclusters[8*w.k+j];
            float mass = w.rec.x*ch.probability*max(0,1+dot(ch.delta,t));
            float ignored;
            fine += Contribution(frame,view,size,mips,mass,center+ch.delta,
                                 ch.covariance,true,ignored,w.metric);
        }
        sum += .5*(fine-w.rgb);
    }
    output[0] = float4(sum*(0.9946076968/max(totalMass,1e-20)), totalMass);
}
