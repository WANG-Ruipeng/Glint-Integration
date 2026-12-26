// Screen the normal pyramid before constructing the per-pixel table.
// Store both the pilot dispatch and the compacted RTXDI dispatch on the GPU.
#include "material.hlsli"
struct FPDomain {
    int2 first; uint2 span; uint level; float2 center, sigma;
    float2 middle; float radius; float4 box; bool candidate;
};
FPDomain fpDomain(float4 P,float4 T,float4 B,float4 N,float4 V){
    FPDomain d=(FPDomain)0;
    d.center=frac(float2(T.w,B.w))*1024;
    d.sigma=float2(N.w,V.w);
    int2 low=int2(floor(d.center-d.sigma-.00025));
    int2 high=int2(floor(d.center+d.sigma+.00025));
    int2 span=high-low+1;
    uint b=uint(max(span.x,span.y));
    d.level=min(7u,(uint)max(0,(int)firstbithigh(b-1u)-1));
    d.first=low>>d.level;
    d.span=uint2((high>>d.level)-d.first+1);
    float3 toLamp=float3(-1.,2.,0.)-P.xyz;
    float3 aim=normalize(float3(1.,-1.75,0.));
    float3 c=toLocal(toLamp,T.xyz,B.xyz,N.xyz);
    float3 view=normalize(toLocal(V.xyz,T.xyz,B.xyz,N.xyz));
    float outer=(1.+1.5*2.0)*halfSize;
    float r=1.414214*outer;
    d.candidate=dot(aim,toLamp)<1.e-5&&c.z+r>=-1.e-5&&view.z>0.;
    float3 bis=view+normalize(c);
    float lampSine=min(1.,r/max(1.e-9,length(c)));
    float lightDistance=lampSine*sqrt(2./(1.+sqrt(saturate(1.-lampSine*lampSine))));
    float s=min(1.,lightDistance/max(1.e-9,length(bis)));
    d.middle=bis.xy/max(1.e-9,length(bis));
    d.radius=lampSine>=.99999||s>=.99999||length(bis)<.05?2.1:
             s*sqrt(2./(1.+sqrt(saturate(1.-s*s))))+.0001;
    d.box=float4(d.middle-d.radius,d.middle+d.radius);
    return d;
}
bool fpIntersects(FPDomain d,float4 boundsXY){
    float2 v=clamp(d.middle,boundsXY.xy,boundsXY.zw)-d.middle;
    return dot(v,v)<=d.radius*d.radius;
}
RWStructuredBuffer<uint> supported:register(u1);
RWByteAddressBuffer destination:register(u2);
[numthreads(1,1,1)]
void fpReset(uint3 id:SV_DispatchThreadID){
    supported[0]=0;
}
[WaveSize(32)]
[numthreads(8,8,1)]
void fpActive(uint3 id:SV_DispatchThreadID) {
    if(any(id.xy>=uint2(width,height)))return;
    uint p=id.y*width+id.x;
    float4 P=gb[5*p];
    bool active=false;
    if(P.w==1){
        FPDomain d=fpDomain(P,gb[5*p+1],gb[5*p+2],gb[5*p+3],gb[5*p+4]);
        if(d.candidate){
            [loop]for(uint k=0;k<d.span.x*d.span.y;k++){
                int2 block=d.first+int2(k%d.span.x,k/d.span.x);
                if(fpIntersects(d,boundAt(block,d.level))){active=true;break;}
            }
        }
        if(!active)output[p*16]=float4(0,0,0,-1);
    }
    if(!active)destination.Store4(16*p,uint4(0,0,0,0));
    uint count=WaveActiveCountBits(active);
    uint prefix=WavePrefixCountBits(active),first=0;
    if(WaveIsFirstLane()&&count>0)InterlockedAdd(supported[0],count,first);
    first=WaveReadLaneFirst(first);
    if(active)supported[1+first+prefix]=p;
}
[numthreads(1,1,1)]
void fpArguments(uint3 id:SV_DispatchThreadID) {
    uint n=supported[0];
    destination.Store3(0,uint3(min(n,1024u),max(1u,(n+1023)/1024),1));
    destination.Store3(12,uint3((n+63)/64,1,1));
}
