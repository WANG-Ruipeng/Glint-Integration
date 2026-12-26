// Common footprint, aluminum response and rotation for the two estimators.
cbuffer Params:register(b0) {
    uint width,height,mapSize,mode,budget,footprint,smallLight,seed;
    float rotation,gridScale,opticalScale,shape;
    uint tileSize,rowStart;
}
RWStructuredBuffer<float4> output:register(u0);

float3 AuthorRichFresnel(float cosine,float3 eta,float3 extinction)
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
float AuthorRichG1(float z,float alpha)
{
    return 2*z/(z+sqrt(z*z+alpha*alpha*max(0,1-z*z)));
}

static const float3 etaAl=float3(1.65700097,.88012516,.52108439);
static const float3 kAl=float3(9.22131490,6.26778707,4.83566175);
float3 toLocal(float3 w,float3 T,float3 B,float3 N) {return float3(dot(w,T),dot(w,B),dot(w,N));}

static const float retained=.994607696772;
float3 rotateLamp(float3 p,float angle) {
    float sn,cs;sincos(angle,sn,cs);
    return float3(cs*p.x+sn*p.z,p.y,-sn*p.x+cs*p.z);
}
