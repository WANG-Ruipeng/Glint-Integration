// Mixed quadrature for the Wu material. Sections 4.1 and S2.
#include "surface.hlsli"
StructuredBuffer<uint> normals:register(t3);
StructuredBuffer<float4> gb:register(t1);

// Wu normals, tiled 8 x 8. The high two bits flag singular faces.
uint rawN(int2 a) {
    uint2 w=asuint(a)&1023u;
    uint tile=(w.y/8)*128+(w.x/8);
    uint k=tile*64+(w.y%8)*8+(w.x%8);
    return normals[k];
}
float2 unpackNormal(uint a) {
    return (float2(a&32767u,(a>>15)&32767u)-16383.0)*1.9532442165659527e-05;
}
float2 loadNormal(int2 a){return unpackNormal(rawN(a));}

TextureCube<float4> envCube : register(t8);
SamplerState bilinear : register(s0);
float3 fetchNormal(float2 xy) {
    int2 cell=(int2)floor(xy);float2 uv=frac(xy);
    uint anchor=rawN(cell+int2(1,0));float2 b=unpackNormal(anchor),c=loadNormal(cell+int2(0,1));
    bool upper=uv.x+uv.y>1;
    float2 p0=upper?loadNormal(cell+1):loadNormal(cell),p1=upper?c:b,p2=upper?b:c;
    if((anchor>>(upper?31:30))&1) {
        p0=b+float2(0,0.0006204032394013997);
        float2 right=b+float2(0.000537284965911771,-0.00031020161970069985);
        float2 left=b+float2(-0.000537284965911771,-0.00031020161970069985);
        p1=upper ? left : right;
        p2=upper ? right : left;
    }
    if(upper)uv=1-uv;
    float2 p=p0+uv.x*(p1-p0)+uv.y*(p2-p0);
    return float3(p,sqrt(max(0,1-dot(p,p))));
}

RWStructuredBuffer<uint> worklist:register(u1);
RWByteAddressBuffer dispatches:register(u2);
struct FrozenPixel {float3 v,tx,ty,n;float2 uv,sz;float angle;};
void rotateBasis(inout FrozenPixel p) {
    p.tx=rotateLamp(p.tx,-p.angle);
    p.ty=rotateLamp(p.ty,-p.angle);
    p.n=rotateLamp(p.n,-p.angle);
}

float2 invGauss(float2 st) {
    float2 h=(2*st-1)*0.9973002039367398;
    float2 t=-log2((1+h)*(1-h));
    float2 y=-1.5654841922605e-10;
    y= 5.6753780979830e-09+t*y;
    y=-7.3413791996285e-08+t*y;
    y= 2.2205050732011e-07+t*y;
    y= 3.3001230144941e-06+t*y;
    y=-1.3714278699533e-05+t*y;
    y=-3.6668581853085e-04+t*y;
    y= 2.6157895481550e-03+t*y;
    y= 7.5811100657991e-02+t*y;
    y= 4.1777137879811e-01+t*y;
    return h*y;
}
float3 unitResponse(FrozenPixel p,float3 h) {
    float vh=dot(p.v,h);
    float3 l=2*vh*h-p.v;
    if(vh<=0 || l.z<=0 || p.v.z<=0 || h.z<=0)return 0;
    float3 d=normalize(p.tx*l.x+p.ty*l.y+p.n*l.z);
    float3 w=AuthorRichFresnel(vh,etaAl,kAl)*(AuthorRichG1(l.z,.04)*vh/h.z);
    return envCube.SampleLevel(bilinear,d,0).rgb*w;
}

// Permute the 2048 lattice samples for locality within the wave.
uint visitOrder(uint i) {
    return ((i&7)*43+((i&31)>>3)*24+(i&~31u)*43)&2047u;
}
float3 directSum(FrozenPixel p,uint lane) {
    rotateBasis(p);
    float3 sum=0;
    [loop]for(uint i=lane;i<2048;i+=32){
        uint j=visitOrder(i);
        float2 st=(float2(j,(j*857)%2048)+.5)/float(2048);
        sum+=unitResponse(p,fetchNormal(p.uv+p.sz*invGauss(st)));
    }
    return WaveActiveSum(sum)*(retained*AuthorRichG1(p.v.z,.04)/(max(p.v.z,1.e-8)*2048));
}

// A shared counter followed by pixel IDs. One indirect group shades eight pixels.
uint counter(){return 0;}
[numthreads(1,1,1)]
void ClearCoverage(){
    worklist[counter()]=0;
    dispatches.Store3(0,uint3(256,0,1));
}
[WaveSize(32)] [numthreads(128,1,1)]
void Coverage(uint n:SV_DispatchThreadID){
    uint pix=n;
    uint block=n>>6;
    pix=((block/(width/8))*8+((n>>3)&7))*width+8*(block%(width/8))+(n&7);
    if(n>=width*height)return;
    if(gb[5*pix].w!=1){output[pix]=0;return;}
    uint count=WaveActiveCountBits(true),offset=WavePrefixCountBits(true);
    uint start=0;
    if(WaveIsFirstLane()){
        InterlockedAdd(worklist[counter()],count,start);
        dispatches.InterlockedMax(4,(start+count+2047)/2048);
    }
    worklist[counter()+1+WaveReadLaneFirst(start)+offset]=pix;
}
// Word offsets in the full Wu atlas. Each node packs four IDs per lane.
StructuredBuffer<uint> materialID:register(t2);
static const uint codebookOffset = 640 + 263168 * 32;
static const uint directionOffset = codebookOffset + 256;

// Node offsets on the 19 periodic grids. Only levels i+j >= 3 are stored.
static const uint starts[25]={0,0,0,0,32768,0,0,49152,81920,98304,0,106496,139264,155648,163840,167936,200704,217088,225280,229376,231424,247808,256000,260096,262144};
struct Stencil {
    uint2 size0,offset;
    float x[4],y[4];
    uint first;
};
// Unit-sum projection onto the four Gaussian filters of Sec. S2.
void axisFit(float ss,float frac0,out float w[4]){
    float inv0=1./(ss*ss+0.48999999999999994);
    float h=0.7*sqrt(2.*inv0);
    float g0=h*exp2(-.7213475204*inv0*(frac0-(-1.5))*(frac0-(-1.5)));
    float g1=h*exp2(-.7213475204*inv0*(frac0-(-0.5))*(frac0-(-0.5)));
    float g2=h*exp2(-.7213475204*inv0*(frac0-(0.5))*(frac0-(0.5)));
    float g3=h*exp2(-.7213475204*inv0*(frac0-(1.5))*(frac0-(1.5)));
    w[0]=3.783221621046e-01+1.581497516874e+00*g0-1.784717248696e+00*g1+9.150884875860e-01*g2-7.118687557639e-01*g3;
    w[1]=1.216778378954e-01-1.784717248696e+00*g0+3.275119229068e+00*g1-2.405490467959e+00*g2+9.150884875860e-01*g3;
    w[2]=1.216778378954e-01+9.150884875860e-01*g0-2.405490467959e+00*g1+3.275119229068e+00*g2-1.784717248696e+00*g3;
    w[3]=3.783221621046e-01-7.118687557639e-01*g0+9.150884875860e-01*g1-1.784717248696e+00*g2+1.581497516874e+00*g3;
}
Stencil stencil(FrozenPixel p){
    Stencil z;
    float2 l=log2(max(float2(1,1),p.sz/(2*gridScale)));
    uint2 lod=min((uint2)l,4);
    if(lod.x+lod.y<3){
        uint a=(uint)clamp(floor(.5*(3.0+l.x-l.y)+.5),
                           0.0,3.0);
        lod=uint2(a,3-a);
    }
    z.size0=512u>>lod;
    z.first=starts[lod.y*5 +lod.x];
    float2 t=float2(z.size0)/1024;
    float2 u=p.uv*t-.5;
    float2 i=floor(u-.5*(3)+.5);
    z.offset=(uint2)(int2)i;
    float2 f=u-i-.5*(3);
    float2 ss=p.sz*t*(1./3.);
    axisFit(ss.x,f.x,z.x);
    axisFit(ss.y,f.y,z.y);
    return z;
}

struct Gathering {float3 sums[4];};
float3 decodeM(uint t,float weight){
    uint a=materialID[codebookOffset + (t & 255)];
    float m=float(a&65535)*(1./257.);
    float2 off=(float2((a>>16)&255,a>>24)-127)*(49./127.);
    return float3(1.,off)*(m*m*weight);
}
Gathering fetchTiles(FrozenPixel p,uint lane) {
    Stencil w=stencil(p);
    Gathering z=(Gathering)0;
    [unroll]for(uint y=0;y<4;y++){
        uint baseRow=w.first+((w.offset.y+y)&(w.size0.y-1))*w.size0.x;
        [unroll]for(uint x=0;x<4;x++){
            uint j=baseRow+((w.offset.x+x)&(w.size0.x-1));
            uint u=materialID[640+32*j+lane];
            float a=w.x[x]*w.y[y];
            [unroll]for(uint n=0;n<4;n++)z.sums[n]+=decodeM(u>>(8*n),a);
        }
    }
    return z;
}

SamplerState trilinear : register(s1);
float4 lerpMip(float3 w,float var){
    float width2=min(262144.,1+12.0*max(0,var)*opticalScale*opticalScale);
    float level=floor(.5*log2(width2));
    float t=saturate((width2*exp2(-2*level)-1)/3);
    return envCube.SampleLevel(trilinear,w,level+t);
}

struct BestParent {
    float score;
    uint k;
    float3 metric,base;
    float2 q;
    float mass;
};
float4 table4(uint i) {
    return asfloat(uint4(materialID[i],materialID[i+1],materialID[i+2],materialID[i+3]));
}
float2 meanAt(uint k) { return asfloat(uint2(materialID[5*k+3],materialID[5*k+4])); }
float3 closureRotate(FrozenPixel p,float3 v){
    return p.tx*v.x+p.ty*v.y+p.n*v.z;
}
// Project the local covariance to a cube face. The midpoint affects ranking only.
float3 closureProbe(FrozenPixel p,float2 q,float3 covariance,uint k,float mass,inout BestParent best){
    float3 h=float3(q,sqrt(max(0,1-dot(q,q))));
    float vh=dot(p.v,h);
    float3 l=2*vh*h-p.v;
    if(vh<=0||l.z<=0||h.z<=0||p.v.z<=0)return 0;
    float3 w=closureRotate(p,l);
    float2 slope=q/h.z;
    float3 H=closureRotate(p,h);
    float2 dv=p.v.xy-p.v.z*slope;
    float3 wx=2*(dv.x*H+vh*(p.tx-p.n*slope.x));
    float3 wy=2*(dv.y*H+vh*(p.ty-p.n*slope.y));
    float3 mag=abs(w);
    bool x=mag.x>=max(mag.y,mag.z);
    bool y=mag.y>=mag.z;
    float3 dir=x?w.yzx:(y?w.zxy:w);
    float3 a0=x?wx.yzx:(y?wx.zxy:wx);
    float3 a1=x?wy.yzx:(y?wy.zxy:wy);
    float2 uv=dir.xy/dir.z;
    float2 s=a0.xy-uv*a0.z;
    float2 t=a1.xy-uv*a1.z;
    float2 u=s*covariance.x+t*covariance.y;
    float2 v=s*covariance.y+t*covariance.z;
    float2 diag=s*u+t*v;
    float b=s.x*u.y+t.x*v.y;
    float dif=diag.x-diag.y;
    float gap=sqrt(dif*dif+4*b*b);
    float axis2=.5*(gap+abs(dif));
    float inv=rsqrt(max(axis2,1e-30));
    float2 span=float2(axis2,b)*inv;
    float variance=.5*(diag.x+diag.y-gap);
    float3 local=float3(dif>=0?span:span.yx,0);
    float3 delta=(x?local.zxy:(y?local.yzx:local))*opticalScale;
    float minor=variance*(65536/(dir.z*dir.z));
    float Jscale=65536/(dir.z*dir.z);
    float2 grad=dv/vh+slope/h.z;
    float3 drift=float3(grad.x*u+grad.y*v,0);
    float3 center=w+(x?drift.zxy:(y?drift.yzx:drift));
    float4 leftTap=lerpMip(center-delta,minor);
    float4 rightTap=lerpMip(center+delta,minor);
    float4 light=.5*(leftTap+rightTap);
    float3 gain=mass*AuthorRichFresnel(vh,etaAl,kAl)*(AuthorRichG1(p.v.z,.04)*AuthorRichG1(l.z,.04)*vh/(p.v.z*h.z));
    float3 base=gain*light.rgb;
    float score=dot(gain,gain);
    float3 sq=leftTap.rgb-rightTap.rgb;
    float3 err=lerpMip(center,.5*(diag.x+diag.y)*Jscale).rgb-light.rgb;
    score*=dot(sq,sq)+4*dot(err,err);
    if(score>best.score){
        best.score=score;best.k=k;best.mass=mass;best.q=q;best.base=base;
        best.metric=.5*Jscale*float3(dot(s,s),2*dot(s,t),dot(t,t));
    }
    return base;
}

// Tilt six child masses while preserving the centroid of the chosen parent.
float3 children(FrozenPixel p,BestParent s) {
    uint a=directionOffset + 1024+8*s.k;
    float2 d=s.q-meanAt(s.k);
    float4 r=table4(a);
    float3 b=table4(a+4).xyz;
    float2 v=float2(dot(r.xy,d),dot(r.yz,d));
    v*=rsqrt(max(1.,r.w*dot(d,v)));
    float2 move=float2(dot(b.xy,v),dot(b.yz,v));
    float3 fine=0;
    [loop]for(uint j=0;j<6;j++){
        uint off=directionOffset + 2048+8*(128*j+s.k);
        float4 node=table4(off);
        float weight=node.z*max(0,1.+dot(node.xy,v));
        float var=dot(s.metric,table4(off+4).xyz);
        float2 q=s.q+(node.xy-move);
        float3 h=float3(q,sqrt(saturate(1-dot(q,q))));
        float vh=dot(p.v,h);
        float3 l=2*vh*h-p.v;
        if(vh>0 && l.z>0 && h.z>0 && p.v.z>0){
            float3 gain=s.mass*AuthorRichFresnel(vh,etaAl,kAl)*(AuthorRichG1(p.v.z,.04)*AuthorRichG1(l.z,.04)*vh/(p.v.z*h.z));
            fine+=weight*gain*lerpMip(closureRotate(p,l),var).rgb;
        }
    }
    return fine;
}

// Each lane selects one of four parent clusters to refine.
float3 filteredSky(FrozenPixel p,uint lane) {
    Gathering z=fetchTiles(p,lane);
    rotateBasis(p);
    float3 rgb=0;
    float mass=0;
    BestParent best=(BestParent)0;
    best.score=-1;
    [unroll]for(uint iter=0;iter<4;iter++){
        uint k=lane+32*iter;
        float3 rec=z.sums[iter];
        rec*=asfloat(materialID[5*k]);
        rec.yz*=asfloat(uint2(materialID[5*k+1],materialID[5*k+2]));
        float2 limit=49*max(0.,rec.x)*asfloat(uint2(materialID[5*k+1],materialID[5*k+2]));
        rec.yz=clamp(rec.yz,-limit,limit);
        mass+=max(rec.x,0);
        if(rec.x>0){
            float2 q=meanAt(k)+rec.yz/max(rec.x,1e-20);
            float3 cov=table4(directionOffset + 4*k).xyz;
            rgb+=closureProbe(p,q,cov,k,rec.x,best);
        }
    }
    // Blend the refined estimate for this material with its two-tap parent.
    float3 correction=0.6598290801048279*(children(p,best)-best.base);
    return WaveActiveSum(max(0,rgb+correction))*(retained/max(1e-10,WaveActiveSum(mass)));
}

[WaveSize(32)] [numthreads(256,1,1)]
void Mixed(uint3 id:SV_GroupID,uint idx:SV_GroupIndex) {
    uint lane=idx&31;
    uint index=8*(256*id.y+id.x)+(idx>>5);
    uint count=counter();
    if(index>=worklist[count])return;
    uint pix=worklist[count+1+index];
    float4 T=gb[5*pix+1],B=gb[5*pix+2],N=gb[5*pix+3],V=gb[5*pix+4];
    FrozenPixel p;
    p.v=normalize(toLocal(V.xyz,T.xyz,B.xyz,N.xyz));
    p.tx=T.xyz;p.ty=B.xyz;p.n=N.xyz;
    p.uv=frac(float2(T.w,B.w))*1024;
    p.sz=float2(N.w,V.w);
    p.angle=rotation;
    float w=smoothstep(32.0,128.0,p.sz.x*p.sz.y);w*=smoothstep(1.,4.,min(p.sz.x,p.sz.y));
    float3 uv=0,atlas=0;
    [branch]if(w<1){
        uv=directSum(p,lane);
    }
    [branch]if(w>0)atlas=filteredSky(p,lane);
    if(!lane)output[pix]=float4(lerp(uv,atlas,w),w);
}
