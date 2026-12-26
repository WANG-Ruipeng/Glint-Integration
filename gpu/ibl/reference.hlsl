// Two independently shifted Sobol estimates on the original triangles and HDR.
#include "surface.hlsli"
StructuredBuffer<float2> normals : register(t0);
StructuredBuffer<float4> gb : register(t1);
StructuredBuffer<float4> illumination : register(t4);
StructuredBuffer<float> parameters : register(t6);
static const float piIBL=3.14159265358979;

float2 loadNormal(int2 a) {uint2 w=asuint(a)&1023;return normals[w.y*1024+w.x];}
void AuthorRichRegularize(float2 anchor,inout float2 p0,inout float2 p1,inout float2 p2,bool upper)
{


    precise float2 ab=upper ? p2-p0 : p0-p2;
    precise float2 ac=upper ? p1-p0 : p1-p2;
    precise float det=ab.x*ac.y-ab.y*ac.x;
    if(abs(det)>=1e-6) return;
    p0=anchor+float2(0,0.0006204032394013997);
    float2 right=anchor+float2(0.000537284965911771,-0.00031020161970069985);
    float2 left=anchor+float2(-0.000537284965911771,-0.00031020161970069985);
    p1=upper ? left : right;
    p2=upper ? right : left;
}

uint hash32(uint x){x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;return x^(x>>16);}
float2 sobol(uint i,uint2 shift) {
    uint gray=i^(i>>1),s=0,v=0x80000000;
    while(gray){if(gray&1)s^=v;gray>>=1;v^=v>>1;}
    return (float2(uint2(reversebits(i^(i>>1)),s)^shift)+.5)*2.3283064365386963e-10;
}
uint directionIndex(int x,int y) {
    int w=int(footprint),h=int(smallLight);
    return clamp(y,0,h-1)*w+((x+w)%w);
}
float2 latlong(float3 p) {
    return float2(frac(atan2(p.x,-p.z)/(2*piIBL)+1)*footprint,
                  acos(clamp(p.y,-1,1))*(smallLight/piIBL));
}
float3 sky(float3 p) {
    float2 uv=latlong(p)-.5;
    int2 ij=(int2)floor(uv);
    float2 f=frac(uv);
    return lerp(lerp(illumination[directionIndex(ij.x,ij.y)].xyz,illumination[directionIndex(ij.x+1,ij.y)].xyz,f.x),
                lerp(illumination[directionIndex(ij.x,ij.y+1)].xyz,illumination[directionIndex(ij.x+1,ij.y+1)].xyz,f.x),f.y);
}
float2 quantile(float2 u) {
    float2 t=saturate(u)*65536;uint2 i=min((uint2)t,65535u);
    return lerp(float2(parameters[i.x],parameters[i.y]),float2(parameters[i.x+1],parameters[i.y+1]),t-i);
}
float3 fetchNormal(float2 xy) {
    int2 cell=(int2)floor(xy);float2 uv=frac(xy);
    float2 b=loadNormal(cell+int2(1,0)),c=loadNormal(cell+int2(0,1));
    bool upper=uv.x+uv.y>1;
    float2 p0=upper?loadNormal(cell+1):loadNormal(cell),p1=upper?c:b,p2=upper?b:c;
    AuthorRichRegularize(b,p0,p1,p2,upper);
    if(upper)uv=1-uv;
    float2 p=p0+uv.x*(p1-p0)+uv.y*(p2-p0);
    return float3(p,sqrt(max(0,1-dot(p,p))));
}
[numthreads(32,1,1)]
void Reference(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    uint pix=(rowStart+group.y)*width+group.x;
    float4 P=gb[5*pix];
    if(P.w!=1){if(lane==0)output[pix]=0;return;}
    float4 T=gb[5*pix+1],B=gb[5*pix+2],N=gb[5*pix+3],V=gb[5*pix+4];
    float3 view=normalize(toLocal(V.xyz,T.xyz,B.xyz,N.xyz));
    float2 center=frac(float2(T.w,B.w))*1024, sigma=float2(N.w,V.w)*gridScale;
    float3 sum=0;
    uint2 shift=uint2(hash32(pix^seed),hash32(pix^seed^0x76329abe));
    for(uint i=lane;i<budget;i+=32) {
        float2 st=sobol(i,shift);
        float3 h=fetchNormal(center+sigma*quantile(st));
        float3 local=2*dot(view,h)*h-view;
        if(local.z<=0)continue;
        float3 dir=rotateLamp(normalize(T.xyz*local.x+B.xyz*local.y+N.xyz*local.z),-rotation);
        float vh=dot(view,h);
        if(view.z<=0||vh<=0||h.z<=0)continue;
        float3 fg=AuthorRichFresnel(vh,etaAl,kAl)*(AuthorRichG1(view.z,.04)*AuthorRichG1(local.z,.04));
        float3 optical=fg*(vh/(view.z*h.z));
        sum+=retained*optical*sky(dir)/budget;
    }
    sum=WaveActiveSum(sum);
    if(lane==0)output[pix]=float4(sum,1);
}
