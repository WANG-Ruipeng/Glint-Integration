// Mixed footprint quadrature. Dispatch one group per query.
#include "two_tap.hlsli"
StructuredBuffer<float4> covariances : register(t3);
TextureCube<float4> environmentMap : register(t4);
// Pack symmetric 2x2 matrices as (xx,xy,yy).
struct Child { float probability; float2 delta; float3 covariance; float2 pad; };
struct Tilt { float3 inverseF; float radius2; float3 between; float pad; };
StructuredBuffer<Child> subclusters : register(t5);
StructuredBuffer<Tilt> tilts : register(t6);
Texture2D<uint> packedNormals : register(t7);
SamplerState bilinear : register(s0);
RWStructuredBuffer<float4> output : register(u0);

cbuffer Probe : register(b0) {
    uint grid; float normalScale, childBlend, reserved;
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
    score = dot(gain,gain)*contrast;
    return gain*light;
}

float2 Multiply(float3 A, float2 v)
{
    return float2(dot(A.xy,v), dot(A.yz,v));
}

struct Winner { float score; uint k; float3 rec; float3 rgb; float3 metric; };

float2 DecodeNormal(uint word)
{
    return (float2(word&32767,(word>>15)&32767)-16383.)*(normalScale/16383.);
}

float2 SurfaceNormal(float2 uv)
{
    uint w,h;
    packedNormals.GetDimensions(w,h);
    uint2 size = uint2(w,h);
    float2 pos = frac(uv)*size;
    uint2 cell = uint2(floor(pos)), mask = size-1;
    float2 f = frac(pos);
    bool upper = f.x+f.y>=1;
    uint anchor = packedNormals[(cell+uint2(1,0))&mask];
    float2 b = DecodeNormal(anchor);
    float2 t = upper ? 1-f.yx : f;
    if ((anchor>>(upper?31:30))&1)
        return b+float2((t.x-t.y)*.00053728496591,(2-3*(t.x+t.y))*.0003102016197);
    float2 c = DecodeNormal(packedNormals[(cell+uint2(0,1))&mask]);
    float2 a = DecodeNormal(packedNormals[(cell+(upper?1:0))&mask]);
    return a+t.x*(b-a)+t.y*(c-a);
}

// Inverse CDF in units of three standard deviations.
float2 DirectUV(uint i)
{
    float2 s = (float2(i,(i*857)%2048)+.5)/2048;
    float2 h = (2*s-1)*.99730020393674;
    float2 x = -log2(1-h*h);
    float2 y = -1.5654841922605e-10;
    y = 5.6753780979830e-9+x*y;
    y = -7.3413791996285e-8+x*y;
    y = 2.2205050732011e-7+x*y;
    y = 3.3001230144941e-6+x*y;
    y = -1.3714278699533e-5+x*y;
    y = -3.6668581853085e-4+x*y;
    y = 2.6157895481550e-3+x*y;
    y = 7.5811100657991e-2+x*y;
    y = 4.1777137879811e-1+x*y;
    return normalizedUV+(halfWidths/1024.)*(h*y);
}

float4 Atlas(GlintFrame frame, float3 view, uint lane, uint size, uint mips)
{
    Winner best = (Winner)0;
    best.score = -1;
    float4 sum = 0;
    [loop] for (uint k=lane;k<128;k+=32) {
        float3 rec = GlintFootprint(normalizedUV,halfWidths,grid,k);
        float score; float3 metric = 0;
        float3 rgb = Contribution(frame,view,size,mips,rec.x,rec.yz,covariances[k].xyz,false,score,metric);
        sum += float4(rgb,rec.x);
        if (score>best.score) {
            Winner w = {score,k,rec,rgb,metric};
            best = w;
        }
    }
    if (best.score>=0) {
        float2 z = best.rec.yz-headers[best.k].center;
        Tilt tilt = tilts[best.k];
        float2 t = Multiply(tilt.inverseF,z);
        t *= rsqrt(max(1,tilt.radius2*dot(z,t)));
        float2 center = best.rec.yz-Multiply(tilt.between,t);
        float3 fine = 0;
        for (uint j=0;j<6;++j) {
            Child ch = subclusters[128*j+best.k];
            float mass = best.rec.x*ch.probability*max(0,1+dot(ch.delta,t));
            float ignored;
            fine += Contribution(frame,view,size,mips,mass,center+ch.delta,
                                 ch.covariance,true,ignored,best.metric);
        }
        sum.xyz += childBlend*(fine-best.rgb);
    }
    return sum;
}

groupshared float4 filtered[32];
groupshared float3 direct[32];
[numthreads(32,1,1)]
void main(uint lane : SV_GroupIndex)
{
    GlintFrame frame = {tangent, bitangent, normal};
    uint size,height,mips;
    environmentMap.GetDimensions(0,size,height,mips);
    float3 view = normalize(localView);
    float w = smoothstep(32,128,halfWidths.x*halfWidths.y)
             *smoothstep(1,4,min(halfWidths.x,halfWidths.y));
    float3 sum = 0;
    if (w<1)
        [loop] for (uint i=lane;i<2048;i+=32) {
            float unused; float3 metric = 0;
            float2 p = SurfaceNormal(DirectUV(i));
            sum += Contribution(frame,view,size,mips,1,p,0,true,unused,metric);
        }
    direct[lane] = sum/2048;
    filtered[lane] = 0;
    if (w>0) filtered[lane] = Atlas(frame,view,lane,size,mips);
    GroupMemoryBarrierWithGroupSync();
    if (lane==0) {
        float3 uv = 0; float4 table = 0;
        for (uint n=0;n<32;++n) {
            uv += direct[n];
            table += filtered[n];
        }
        float3 rgb = lerp(uv,table.xyz/max(table.w,1e-10),w);
        output[0] = float4(.9946076968*rgb,table.w);
    }
}
