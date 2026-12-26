cbuffer Params:register(b0) {
    uint width,height,mapSize,mode,budget,footprint,smallLight,seed;
    float halfSize,unused1,unused2,unused3;
    uint tileSize,rowStart;
}
StructuredBuffer<float2> normals:register(t0);
StructuredBuffer<float4> gb:register(t1);
StructuredBuffer<float4> bounds:register(t2);
RWStructuredBuffer<float4> output:register(u0);
static const float3 etaAl=float3(1.65700097,.88012516,.52108439);
static const float3 kAl=float3(9.22131490,6.26778707,4.83566175);
float3 toLocal(float3 w,float3 T,float3 B,float3 N) {return float3(dot(w,T),dot(w,B),dot(w,N));}
float2 loadNormal(int2 a) {uint2 w=asuint(a)&1023;return normals[w.y*1024+w.x];}
float4 boundAt(int2 cell,uint level) {
    uint n=1024u>>level;uint2 xy=asuint(cell)&(n-1);
    return bounds[(1048576-n*n)*4/3+xy.y*n+xy.x];
}
uint undilate(uint m) {
    m=(m|(m>>1))&0x33333333u;m=(m|(m>>2))&0x0f0f0f0fu;return (m|(m>>4))&255u;
}
uint hash32(uint x){x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;return x^(x>>16);}
float2 sobol(uint i,uint2 shift) {
    uint gray=i^(i>>1),s=0,v=0x80000000;
    while(gray){if(gray&1)s^=v;gray>>=1;v^=v>>1;}
    return (float2(uint2(reversebits(i^(i>>1)),s)^shift)+.5)*2.3283064365386963e-10;
}
float Cross(float2 a,float2 b) { return a.x*b.y-a.y*b.x; }
struct Polygon { float2 points[12]; uint count; };
Polygon PolygonClip(Polygon inputPoly,float3 plane)
{
    Polygon result=(Polygon)0;
    float2 a=inputPoly.points[inputPoly.count-1];
    float ga=dot(plane.xy,a)+plane.z;
    for(uint i=0;i<inputPoly.count;++i) {
        float2 b=inputPoly.points[i];
        float gb=dot(plane.xy,b)+plane.z;
        if((ga<0 && gb>0) || (ga>0 && gb<0))
            result.points[result.count++]=lerp(a,b,ga/(ga-gb));
        if(gb>=0) result.points[result.count++]=b;
        a=b;
        ga=gb;
    }
    return result;
}
// For the lower face p0,p1,p2 are raw a,b,c. For the upper face they
// are d,c,b in the UV frame (x,y)=(1-u,1-v). Both use raw b as anchor.
void Regularize(float2 anchor,inout float2 p0,inout float2 p1,inout float2 p2,bool upper)
{
    // Match the evaluation order of glint.h::area3(a,b,c) used for the
    // triangle's degeneracy decision. The upper face uses area3(b,c,d).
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

float3 Fresnel(float cosine,float3 eta,float3 extinction)
{
    float cos2=cosine*cosine,sin2=max(0,1-cos2);
    float3 eta2=eta*eta,k2=extinction*extinction;
    float3 t=eta2-k2-sin2;
    float3 a2plusb2=sqrt(t*t+4*eta2*k2);
    float3 a=sqrt(max(0,0.5*(a2plusb2+t)));
    float3 t1=a2plusb2+cos2,t2=2*cosine*a;
    float3 rs=(t1-t2)/(t1+t2);
    float3 t3=cos2*a2plusb2+sin2*sin2,t4=t2*sin2;
    return 0.5*rs*(1+(t3-t4)/(t3+t4));
}

float G1(float z,float alpha)
{
    // Equivalent to 2/(1+sqrt(1+alpha^2*tan^2(theta))), without tan^2.
    return 2*z/(z+sqrt(z*z+alpha*alpha*max(0,1-z*z)));
}

float Kernel(float2 deltaTex,float2 sigma)
{
    float2 u=deltaTex/sigma;
    // The caller clips to [-sigma,+sigma]^2. As in Wu's source we retain
    // the Gaussian tails' omitted mass and do not renormalize the box.
    return (4.5/3.141592653589793)*exp(-4.5*dot(u,u))/(sigma.x*sigma.y);
}

float4 Weight(float3 view,float2 p,float2 deltaTex,float2 sigma,
                        float3 eta,float3 extinction,float alpha)
{
    float3 h=float3(p,sqrt(max(0.0,1.0-dot(p,p))));
    float vh=dot(view,h);
    float rz=2*vh*h.z-view.z;
    float k=Kernel(deltaTex,sigma);
    if (view.z<=0 || vh<=0 || rz<=0 || h.z<=0) return float4(0,0,0,k);
    float G=G1(view.z,alpha)*G1(rz,alpha);
    float3 F=Fresnel(vh,eta,extinction);
    return k*float4(F*(G*vh/(view.z*h.z)),1);
}
StructuredBuffer<float4> illumination : register(t4);
StructuredBuffer<float> parameters : register(t6); // Truncated Gaussian inverse CDF
Texture2D<float4> envTexture : register(t7);
SamplerState bilinear : register(s0);
static const float piIBL=3.14159265358979;
static const float retained=.994607696772;

float3 rotateLamp(float3 p,float angle) {
    float sn,cs;sincos(angle,sn,cs);
    return float3(cs*p.x+sn*p.z,p.y,-sn*p.x+cs*p.z);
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
#if REFERENCE
    float2 uv=latlong(p)-.5;
    int2 ij=(int2)floor(uv);
    float2 f=frac(uv);
    return lerp(lerp(illumination[directionIndex(ij.x,ij.y)].xyz,illumination[directionIndex(ij.x+1,ij.y)].xyz,f.x),
                lerp(illumination[directionIndex(ij.x,ij.y+1)].xyz,illumination[directionIndex(ij.x+1,ij.y+1)].xyz,f.x),f.y);
#else
    return envTexture.SampleLevel(bilinear,latlong(p)/float2(footprint,smallLight),0).rgb;
#endif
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
    Regularize(b,p0,p1,p2,upper);
    if(upper)uv=1-uv;
    float2 p=p0+uv.x*(p1-p0)+uv.y*(p2-p0);
    return float3(p,sqrt(max(0,1-dot(p,p))));
}
