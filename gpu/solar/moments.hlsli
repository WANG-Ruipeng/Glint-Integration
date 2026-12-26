// Integrals of (1,x,y,xy) over a triangle intersected with [0,1]^2.
// Accumulate each surviving oriented boundary segment. The coordinates of
// the material triangle have already been translated into this cell.
bool retain(float g,float dg,inout float lo,inout float hi,bool exclusive){
    if(abs(dg)<1e-12)return exclusive?g>0:g>=0;
    float t=-g/dg;
    if(dg>0)lo=max(lo,t);else hi=min(hi,t);
    return lo<hi;
}
float4 contribution(float2 a,float2 b){
    float cr=Cross(a,b);
    return cr*float4(.5,(a+b)/6.,(2*a.x*a.y+a.x*b.y+b.x*a.y+2*b.x*b.y)/24.);
}
float4 materialEdge(float2 a,float2 b){
    float2 d=b-a;float lo=0,hi=1;
    if(!retain(a.x,d.x,lo,hi,false)||!retain(1-a.x,-d.x,lo,hi,false)||
       !retain(a.y,d.y,lo,hi,false)||!retain(1-a.y,-d.y,lo,hi,false))return 0;
    return contribution(saturate(a+lo*d),saturate(a+hi*d));
}
float4 lightEdge(float2 u,float2 d,float2 a,float2 b,float2 c){
    float lo=0,hi=1;
    // Material boundary owns coincident edges.
    if(!retain(Cross(b-a,u-a),Cross(b-a,d),lo,hi,true)||
       !retain(Cross(c-b,u-b),Cross(c-b,d),lo,hi,true)||
       !retain(Cross(a-c,u-c),Cross(a-c,d),lo,hi,true))return 0;
    return contribution(u+lo*d,u+hi*d);
}
float3 fastCell(float2 q,float2 ex,float2 ey,uint cell,float2 p,float2 px,float2 py,
                float2 delta,float sgn,float2 sz,float3 v
                ){
    float det=Cross(ex,ey);
    if(abs(det)<1e-9)return 0;
    float2 a=q,b=q+(det>0?ex:ey),c=q+(det>0?ey:ex);
    float4 m=materialEdge(a,b)+materialEdge(b,c)+materialEdge(c,a);
    // Bottom and left edges of the unit square have zero cross product.
    m+=lightEdge(float2(1,0),float2(0,1),a,b,c)+lightEdge(float2(1,1),float2(-1,0),a,b,c);
    if(m.x<=1e-10)return 0;
    float2 center=saturate(m.yz/m.x)-q;
    float2 uv=saturate(float2(Cross(center,ey),Cross(ex,center))/det);
    float3 A=cornerRGB[cell],B=cornerRGB[cell+1],C=cornerRGB[cell+5],D=cornerRGB[cell+6];
    float3 integrated=A*m.x+(B-A)*m.y+(C-A)*m.z+(A-B-C+D)*m.w;
    return max(0,integrated)/abs(det)*Weight(v,p+px*uv.x+py*uv.y,delta+sgn*uv,sz,etaAl,kAl,.04).rgb;
}
