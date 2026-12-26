#include "common.hlsli"
StructuredBuffer<float4> current : register(t3), history : register(t5);
RWStructuredBuffer<float4> solar : register(u1), previousMean : register(u2);
static const float3 Y=float3(.2126,.7152,.0722);
struct Surface {float3 T,B,N,v;float2 center,sz;};
Surface surface(uint p){
    Surface s;float4 t=gb[5*p+1],b=gb[5*p+2],n=gb[5*p+3],v=gb[5*p+4];
    s.T=t.xyz;s.B=b.xyz;s.N=n.xyz;s.v=normalize(toLocal(v.xyz,s.T,s.B,s.N));
    s.center=frac(float2(t.w,b.w))*1024;s.sz=float2(n.w,v.w);return s;
}
float randomOpen(uint key){return ((hash32(key)>>9)+.5)/8388608.;}
float3 background(Surface s,float2 st){
    float3 h=fetchNormal(s.center+s.sz*quantile(st));float vh=dot(s.v,h);
    float3 l=2*vh*h-s.v;
    if(s.v.z<=0||l.z<=0||h.z<=0||vh<=0)return 0;
    float3 world=normalize(l.x*s.T+l.y*s.B+l.z*s.N);
    return sky(rotateLamp(world,-halfSize))*Fresnel(vh,etaAl,kAl)*
        (G1(s.v.z,.04)*G1(l.z,.04)*retained*vh/(s.v.z*h.z));
}
#if POINT
float area3(float2 a,float2 b,float2 c) {
    precise float2 d=a-c,e=b-c;precise float ar=d.x*e.y-d.y*e.x;return ar;
}
float faceDensity(float2 h,float2 a,float2 b,float2 c,float2 d,uint side,float2 delta,float scale,float2 sigma) {
    float2 p0=side?d:a,p1=side?c:b,p2=side?b:c;
    Regularize(b,p0,p1,p2,side!=0);
    float det=area3(p0,p1,p2);
    float inv=(det>=0?1:-1)/max(abs(det),1e-6);
    float2 uv=float2(area3(h,p2,p0),area3(h,p0,p1))*inv;
    if(any(uv<0)||uv.x+uv.y>1)return 0;
    float2 dtex=delta+(side?1-uv:uv)*scale;
    return all(abs(dtex)<=sigma)?abs(inv)*scale*scale*Kernel(dtex,sigma):0;
}
// Point baseline traverses the hierarchy down to regularized leaves.
float pointDensity(float2 uv,float2 sigma,float2 h,float threshold) {
    float sum=0;
    int2 t0=(int2)floor((uv-sigma)/16),t1=(int2)ceil((uv+sigma)/16);
    [loop]for(int y=t0.y;y<t1.y;y++)[loop]for(int x=t0.x;x<t1.x;x++){
        int2 root=int2(x,y)*16;
        uint m=0,level=4;
        [loop]while(m<256) {
            uint side=1u<<level;
            int2 cell=root+int2(undilate(m&0x55),undilate((m>>1)&0x55));
            float4 box=boundAt(cell>>level,level);
            if(all(h>=box.xy)&&all(h<=box.zw)&&all(cell+int(side)>uv-sigma)&&all(cell<uv+sigma)){
                float2 a,b,c,d;
                if(level){
                    level--;continue;
                } else {a=loadNormal(cell);b=loadNormal(cell+int2(1,0));c=loadNormal(cell+int2(0,1));d=loadNormal(cell+1);}
                float2 delta=float2(cell)-uv;
                sum+=faceDensity(h,a,b,c,d,0,delta,side,sigma)+faceDensity(h,a,b,c,d,1,delta,side,sigma);
            }
            m+=side*side;level=min(4u,(uint)firstbitlow(m)>>1);
        }
    }
    return sum;
}
float2 drawSun(float u,float2 jitter){
    float total=illumination[42].z;
    uint which=6;float partial=0;
    [unroll]for(uint k=0;k<6;k++){
        uint node=6+k%3+5*(k/3);
        partial+=dot(illumination[20+node].rgb,Y);
        if(u*total<partial&&which==6)which=k;
    }
    which=min(which,5u);
    float2 tent=lerp(-1+sqrt(2*jitter),1-sqrt(2*(1-jitter)),float2(jitter>=.5));
    return float2(1+which%3,1+which/3)+tent;
}
float3 sunPoint(Surface s,float2 pos){
    int2 cell=clamp(int2(floor(pos)),int2(0,0),int2(3,2));
    float2 f=pos-cell;uint k=20+5*cell.y+cell.x;
    float3 E=lerp(lerp(illumination[k].rgb,illumination[k+1].rgb,f.x),
                  lerp(illumination[k+5].rgb,illumination[k+6].rgb,f.x),f.y);
    float pdf=dot(E,Y)/illumination[42].z;
    if(pdf<=0)return 0;
    float2 angle=(illumination[42].xy+pos)*float2(2*piIBL/1024,piIBL/512);
    float sp,cp,st,ct;sincos(angle.x,sp,cp);sincos(angle.y,st,ct);
    float3 l=toLocal(rotateLamp(float3(st*sp,ct,-st*cp),halfSize),s.T,s.B,s.N);
    if(s.v.z<=0||l.z<=0)return 0;
    float3 h=normalize(s.v+l);
    if(h.z<=0||any(h.xy<illumination[41].xy)||any(h.xy>illumination[41].zw))return 0;
    float D=pointDensity(s.center,s.sz,h.xy,0);
    float jac=st*(2*piIBL/1024)*(piIBL/512);
    return E*Fresnel(dot(s.v,h),etaAl,kAl)*
        (D*G1(s.v.z,.04)*G1(l.z,.04)*jac/(4*s.v.z*pdf));
}
#endif
float target(float3 F){return max(dot(F,Y),unused2);}
void stream(float3 rgb,float2 st,uint tag,float scale,float u,inout float best,inout float sum,
            inout float4 chosen){
    float h=target(rgb),w=h*scale,key=-log(u)/w;sum+=w;
    if(key<best){best=key;chosen=float4(st,tag,h);}
}
void storeReservoir(uint index,uint lane,float best,float sum,float4 chosen){
    float mass=WaveActiveSum(sum),win=WaveActiveMin(best);
    uint idx=WaveActiveMin(best==win?lane:32u);
    chosen=WaveReadLaneAt(chosen,idx);
    if(!lane)output[index]=float4(chosen.xyz,mass/chosen.w);
}
[numthreads(32,1,1)]
void init(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){
    uint p=group.y*width+group.x;
    if(gb[p*5].w!=1){
        if(!lane){
            output[2*p]=0;output[2*p+1]=0;
        }
        return;
    }
    Surface s=surface(p);
    uint root=hash32(p^hash32(seed));
    uint2 shift=uint2(hash32(root^0x3b872a95),hash32(root^0x9318c7e9));
    float best=1e35,sum=0;float4 chosen=0;float3 localSum=0;
    for(uint i=lane;i<budget;i+=32){
        float2 st=sobol(i,shift);
        float3 value=background(s,st);
        localSum+=value;
        stream(value,st,0,1./budget,randomOpen(root^hash32(i+0x3717u)),best,sum,chosen);
    }
#if POINT
    float3 pointSum=0;
    for(uint j=lane;j<tileSize;j+=32){
        float2 uv=drawSun((j+randomOpen(root^0x7ae1u))/tileSize,sobol(j,shift^uint2(197331,0x2da9ab74)));
        float3 rgb=sunPoint(s,uv);
        pointSum+=rgb/tileSize;
    }
    pointSum=WaveActiveSum(pointSum);if(!lane)solar[p]=float4(pointSum,0);
#endif
    storeReservoir(2*p,lane,best,sum,chosen);
    localSum=WaveActiveSum(localSum)/budget;
    if(!lane)output[2*p+1]=float4(localSum,0);
}
// Fresh source reservoirs only. Static camera reprojection is the identical pixel.
groupshared uint eligible[32];
groupshared float4 endpoints[32];
uint countSources(uint first){
    return eligible[first]+eligible[first+1]+eligible[first+2]+eligible[first+3]+eligible[first+4]+eligible[first+5];
}
[numthreads(32,1,1)]
void combine(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){
    uint p=group.y*width+group.x;
    if(gb[p*5].w!=1){if(!lane)output[p]=0;return;}
    const int2 shifts[5]={int2(0,0),int2(1,0),int2(-1,0),int2(0,1),int2(0,-1)};
    Surface s=surface(p);float w=0,h=1;float3 rgb=0;bool valid=false;
    uint sourceLane=lane;
    bool available=lane!=0;
    if(available&&(sourceLane<5||(sourceLane==5&&unused3>0))){
        int2 xy=int2(group.xy)+(sourceLane==5?int2(0,0):shifts[min(sourceLane,4u)]);
        if(all(xy>=0)&&all(xy<int2(width,height))){
            uint src=xy.y*width+xy.x;
            valid=gb[5*src].w==1&&dot(s.N,gb[5*src+3].xyz)>=.95;
            if(valid){
                src=2*src;
                float4 record=sourceLane==5?history[src]:current[src];
                if(record.z<.5)rgb=background(s,record.xy);
                h=target(rgb);w=record.w*h;
            }
        }
    }
    // Materialize every lane before normalizing. DXC can otherwise sink a wave
    // count into separate control-flow paths for history, neighbors and rejects.
    eligible[lane]=valid?1u:0u;
    endpoints[lane]=float4(rgb,w);
    GroupMemoryBarrierWithGroupSync();
    valid=eligible[lane]!=0;rgb=endpoints[lane].rgb;h=target(rgb);w=endpoints[lane].w;
    uint m=countSources(0);
    // Conditional expectation over imported winners. Current candidates have
    // already been shaded; keep their full sum with one unit of weight each.
    float3 imported=WaveActiveSum(valid?rgb*(w/h):0);
    float3 color=(budget*current[2*p+1].rgb+imported)/(budget+m);
    color+=solar[p].rgb;
    if(!lane){
        if(unused3>0)color=lerp(previousMean[p].rgb,color,1/(1+unused3));
        output[p]=float4(color,1);
    }
}
[numthreads(32,1,1)]
void rawReference(uint3 group:SV_GroupID,uint lane:SV_GroupIndex){
    uint p=group.y*width+group.x;
    if(gb[p*5].w!=1){if(!lane)output[p]=0;return;}
    Surface s=surface(p);float3 sum=0;
    uint2 shift=uint2(hash32(p^seed),hash32(p^seed^0x7394affe));
    for(uint i=lane;i<budget;i+=32)sum+=background(s,sobol(i,shift));
    sum=WaveActiveSum(sum)/budget;
    if(!lane)output[p]=float4(sum,1);
}
