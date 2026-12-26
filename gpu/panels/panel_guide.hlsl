// The support queue contains only potentially contributing pixels.
// Four waves build one RGB table and choose a panel by its RGB norm.
#include "material.hlsli"
RWStructuredBuffer<float4> fpDraw : register(u1);
groupshared uint3 fpBins[16];

float open01(uint k) { return ((hash32(k)>>9)+.5)/8388608.; }
float2 fpRule(uint i,uint2 shift,uint nDraw,uint generator,uint phase){

    // The four passes sample distinct cosets of a common shifted lattice.
    uint n=4*nDraw;
    uint idx=4*i+(reversebits(phase)>>30);
    uint2 fixedOffset=uint2(idx,idx*generator)<<(32-firstbithigh(n));
    float2 s=(float2(fixedOffset+shift)+.5)*2.3283064365386963e-10;
    return s;
}

struct HitRecord {uint lamp; uint3 flux; };
HitRecord fpTrace(uint i,uint2 shift,float4 P,float4 T,float4 B,float4 N,float4 V,uint nDraw,uint gen,uint phase){
    HitRecord rec=(HitRecord)0;
    rec.lamp=16;
    float2 center=frac(float2(T.w,B.w))*1024,sigma=float2(N.w,V.w);
    float3 view=normalize(toLocal(V.xyz,T.xyz,B.xyz,N.xyz));
    float3 aim=normalize(float3(1,-1.75,0)),ax=float3(0,0,1),ay=cross(aim,ax);
    float3 base=float3(-1,2,0);
    float2 s=fpRule(i,shift,nDraw,gen,phase);
    float sn,cs;sincos(6.28318530718*s.y,sn,cs);
    float2 offset=sqrt(-2*log(max(1e-12,s.x)))*float2(cs,sn)/3;
    if(any(abs(offset)>1)||P.w!=1)return rec;
    float2 xy=center+offset*sigma, uv=frac(xy);int2 cell=int2(floor(xy));
    float2 b=loadNormal(cell+int2(1,0)),c=loadNormal(cell+int2(0,1));
    bool top=uv.x+uv.y>1;
    float2 a=top?loadNormal(cell+1):loadNormal(cell),d=top?c:b,e=top?b:c;
    AuthorRichRegularize(b,a,d,e,top); if(top)uv=1-uv;
    float2 p=a+(d-a)*uv.x+(e-a)*uv.y;
    float3 h=float3(p,sqrt(saturate(1-dot(p,p)))),wi=2*dot(view,h)*h-view;
    if(wi.z<=0||dot(view,h)<=0||h.z<=0)return rec;
    float3 world=T.xyz*wi.x+B.xyz*wi.y+N.xyz*wi.z;
    float denom=dot(world,aim);
    if(denom>=-1e-7)return rec;
    float t=dot(base-P.xyz,aim)/denom;
    float3 offsetWorld=P.xyz+t*world-base;
    float2 g=float2(dot(offsetWorld,ax),dot(offsetWorld,ay))/(2.0*halfSize)+1.5;
    int2 lamp=int2(floor(g+.5));
    if(t<=0||any(lamp<0)||any(lamp>3)||any(abs(g-lamp)>1/2.0))return rec;
    float3 weight=AuthorRichFresnel(dot(view,h),etaAl,kAl)
        *(AuthorRichG1(view.z,.04)*AuthorRichG1(wi.z,.04)*dot(view,h)/(view.z*h.z));
    rec.flux=uint3(round(weight*min(16384.,134217728./nDraw)));
    rec.lamp=lamp.y*4+lamp.x;
    return rec;
}

uint fpMultiplier(uint n){
    return n==32?23:n==64?71:n==128?67:n==256?271:n==512?47:n==1024?671:n==2048?1307:n==4096?1435:6961;
}

uint2 fpShift(uint pix){
    uint stream=seed;
    stream-=(mode&3u)*19349663u;
    return uint2(hash32(pix^stream^0x58fc392d),hash32(pix^stream^0x37f76da1));
}

StructuredBuffer<uint> fpList:register(t5);

void fpPixel(uint pix,uint lane){
    float4 P=gb[5*pix];
    if(P.w!=1){
        if(lane==0)fpDraw[pix]=0;
        return;
    }
    if(lane<16){
        fpBins[lane]=0;
    }
    GroupMemoryBarrierWithGroupSync();
    float4 T=gb[5*pix+1],B=gb[5*pix+2],N=gb[5*pix+3],V=gb[5*pix+4];
    uint2 shift=fpShift(pix);
    // Give spare waves extra work when the support queue is short.
    uint k=max(1u,fpList[0]);
    uint per=(uint(unused1)+k-1)/k;
    uint nDraw=min(32768u,budget<<(per==1?0:uint(firstbithigh(per-1)+1)));
    uint gen=nDraw==32768?49531:nDraw==16384?23679:fpMultiplier(nDraw);
    for(uint i=lane;i<nDraw;i+=32*4){
        HitRecord h=fpTrace(i,shift,P,T,B,N,V,nDraw,gen,mode&3u);
        if(h.lamp==16)continue;
        uint k=h.lamp;
        InterlockedAdd(fpBins[k].x,h.flux.x);
        InterlockedAdd(fpBins[k].y,h.flux.y);
        InterlockedAdd(fpBins[k].z,h.flux.z);
    }
    GroupMemoryBarrierWithGroupSync();
    if(!WaveActiveAnyTrue(lane==0))return;
    lane=WaveGetLaneIndex();
    uint j=lane&15;
    float3 rgb=float3(fpBins[j])*(400./min(134217728.,16384.*nDraw));
    float signal=length(rgb);
    float total=WaveActiveSum(lane<16?signal:0);
    float q=total>0?signal/total:.0625;
    // An exponential race samples the categorical distribution in one wave.
    float key=lane<16&&q>0?-log(open01(pix^hash32(seed+lane+0xa18f64c7)))/q:3.4e38;
    float best=WaveActiveMin(key);
    uint winner=WaveActiveMin(key==best?lane:32u);
    float selected=WaveReadLaneAt(q,winner);
    if(lane<16){
        output[pix*16+j]=float4(rgb,q);
    }
    if(lane==0)fpDraw[pix]=float4(winner,1/selected,selected,1);
}

[WaveSize(32)]
[numthreads(32*4,1,1)]
void footprintPilot(uint3 id:SV_GroupID,uint lane:SV_GroupIndex){
    uint workIndex=id.y*1024+id.x;
    if(workIndex>=fpList[0])return;
    fpPixel(fpList[1+workIndex],lane);
}
