// 2,048 shifted Sobol queries estimate per-panel importance.
// Mix in a 15% floor to retain support at every sampled point.
#include "material.hlsli"
groupshared uint3 bins[16];

RWStructuredBuffer<float4> rawDraw : register(u1);
RWStructuredBuffer<float4> directSum : register(u2);
float randomOpen(uint key) { return ((hash32(key)>>9)+.5)/8388608.; }

float2 guideSobol(uint i,uint2 shift) {
    uint gray=i^(i>>1);
    uint bits=gray;
    bits^=(bits>>1)&0x55555555u;
    bits^=(bits>>2)&0x33333333u;
    bits^=(bits>>4)&0x0f0f0f0fu;
    bits^=(bits>>8)&0x00ff00ffu;
    bits^=bits>>16;
    return (float2(uint2(reversebits(gray),reversebits(bits))^shift)+.5)*2.3283064365386963e-10;
}

[WaveSize(32)]
[numthreads(32 * 8,1,1)]
void pilot(uint3 id:SV_GroupID,uint lane:SV_GroupIndex) {
    id.y+=rowStart;
    uint pix=id.y*width+id.x;
    if(gb[5*pix].w!=1){
        if(lane==0){
            rawDraw[pix]=0;
            directSum[pix]=0;
        }
        return;
    }
    if(lane<16)bins[lane]=0;
    GroupMemoryBarrierWithGroupSync();
    float4 P=gb[5*pix],T=gb[5*pix+1],B=gb[5*pix+2],N=gb[5*pix+3],V=gb[5*pix+4];
    float2 center=frac(float2(T.w,B.w))*1024,sigma=float2(N.w,V.w);
    float3 view=normalize(toLocal(V.xyz,T.xyz,B.xyz,N.xyz));
    float3 aim=normalize(float3(1,-1.75,0)), ax=float3(0,0,1), ay=cross(aim,ax);
    float3 base=float3(-1,2,0);
    uint2 shift=uint2(hash32(pix^seed^0x58fc392d),hash32(pix^seed^0x37f76da1));
    for(uint i=lane;i<budget;i+=32*8){
        float2 s=guideSobol(i,shift);
        float sn,cs;sincos(6.28318530718*s.y,sn,cs);
        float2 offset=sqrt(-2*log(max(1e-12,s.x)))*float2(cs,sn)/3;
        if(any(abs(offset)>1)||P.w!=1)continue;
        float2 xy=center+offset*sigma, uv=frac(xy);int2 cell=int2(floor(xy));
        float2 b=loadNormal(cell+int2(1,0)),c=loadNormal(cell+int2(0,1));
        bool top=uv.x+uv.y>1;
        float2 a=top?loadNormal(cell+1):loadNormal(cell),d=top?c:b,e=top?b:c;
        AuthorRichRegularize(b,a,d,e,top); if(top)uv=1-uv;
        float2 p=a+(d-a)*uv.x+(e-a)*uv.y;
        float3 h=float3(p,sqrt(saturate(1-dot(p,p)))),wi=2*dot(view,h)*h-view;
        if(wi.z<=0||dot(view,h)<=0||h.z<=0)continue;
        float3 world=T.xyz*wi.x+B.xyz*wi.y+N.xyz*wi.z;
        float denom=dot(world,aim);
        if(denom>=-1e-7)continue;
        float t=dot(base-P.xyz,aim)/denom;
        float3 offsetWorld=P.xyz+t*world-base;
        float2 g=float2(dot(offsetWorld,ax),dot(offsetWorld,ay))/(2.0*halfSize)+1.5;
        int2 lamp=int2(floor(g+.5));
        if(t<=0||any(lamp<0)||any(lamp>3)||any(abs(g-lamp)>1/2.0))continue;
        float3 weight=AuthorRichFresnel(dot(view,h),etaAl,kAl)
            *(AuthorRichG1(view.z,.04)*AuthorRichG1(wi.z,.04)*dot(view,h)/(view.z*h.z));
        uint3 fixedWeight=uint3(round(weight*16384.));
        uint k=lamp.y*4+lamp.x;
        InterlockedAdd(bins[k].x,fixedWeight.x);
        InterlockedAdd(bins[k].y,fixedWeight.y);
        InterlockedAdd(bins[k].z,fixedWeight.z);
    }
    GroupMemoryBarrierWithGroupSync();
    if(!WaveActiveAnyTrue(lane==0))return;
    lane=WaveGetLaneIndex();
    uint j=lane&15;
    float3 rgb=float3(bins[j])*(400./(16384.*max(1u,budget)));
    float hprob=saturate(dot(rgb,1./1200.));
    float signal=hprob/max(1.-hprob,1.e-7);
    float total=WaveActiveSum(lane<16?signal:0);
    precise float3 lamp=panelCenter(j,halfSize);
    float3 delta=lamp-P.xyz;
    float3 L=normalize(delta),H=normalize(L+V.xyz);
    float z=saturate(dot(H,N.xyz));
    float m=(.02+exp(-.5*(1-z*z)/(.14*.14)))*(.02+saturate(dot(L,N.xyz)))/dot(delta,delta);
    float qm=m/WaveActiveSum(lane<16?m:0);
    float q=total>0?lerp(signal/total,qm,unused1):qm;
    float key=lane<16?-log(randomOpen(pix^hash32(seed+lane+0xa18f64c7)))/q:3.4e38;
    float best=WaveActiveMin(key);
    uint winner=WaveActiveMin(key==best?lane:32u);
    float selected=WaveReadLaneAt(q,winner);
    if(lane<16)output[pix*16+j]=float4(rgb,q);
    float3 sum=WaveActiveSum(lane<16?rgb:0);
    if(lane==0) {
        rawDraw[pix]=float4(winner,1/selected,selected,P.w==1);
        directSum[pix]=float4(sum,total);
    }
}
