// Kloofendal's nonzero excess spans 3x2 HDR vertices and 4x3 bilinear cells.
#include "common.hlsli"
#define SOLAR_WAVES 4
struct SunChart { float2 p,dx,dy,xy; float inv; };
groupshared float3 waveTotals[SOLAR_WAVES];
groupshared float2 vertices[20];
groupshared float3 cornerRGB[20];
#include "moments.hlsli"
float2 coordinates(SunChart chart,float2 p){
    float2 d=p-chart.p;
    return chart.xy+float2(Cross(d,chart.dy),Cross(chart.dx,d))*chart.inv;
}
Polygon plane(Polygon poly,float3 g){
    if(poly.count<3)return poly;
    return PolygonClip(poly,g);
}
float3 cellIntegral(Polygon poly,float2 x0,float2 dx,float2 dy,uint cell,
                    float2 p,float2 px,float2 py,float2 delta,float signUV,float2 sz,float3 v){
    if(poly.count<3)return 0;
    float3 A=cornerRGB[cell],B=cornerRGB[cell+1],C=cornerRGB[cell+5],D=cornerRGB[cell+6];
    float3 colorMass=0;float mass=0;float2 first=0;
    float2 a=poly.points[0];float2 qa=saturate(x0+dx*a.x+dy*a.y);
    [loop]for(uint j=1;j+1<poly.count;++j){
        float2 b=poly.points[j],c=poly.points[j+1];
        float ar=.5*abs(Cross(b-a,c-a));
        float2 qb=saturate(x0+dx*b.x+dy*b.y),qc=saturate(x0+dx*c.x+dy*c.y);
        float2 sum=qa+qb+qc;
        float exy=(sum.x*sum.y+qa.x*qa.y+qb.x*qb.y+qc.x*qc.y)/12;
        colorMass+=ar*(A+(B-A)*(sum.x/3)+(C-A)*(sum.y/3)+(A-B-C+D)*exy);
        mass+=ar;first+=ar*(a+b+c)/3;
    }
    if(mass<=0)return 0;
    float2 u=first/mass;
    return max(colorMass,0)*Weight(v,p+px*u.x+py*u.y,delta+signUV*u,sz,etaAl,kAl,.04).rgb;
}
float3 integrateFace(float2 a,float2 b,float2 c,float2 lo,float2 hi,float2 delta,float sgn,
                     float2 sz,float3 v,SunChart whole){
    if(any(lo>=hi)||lo.x+lo.y>=1)return 0;
    Polygon shape=(Polygon)0;
    shape.count=4;shape.points[0]=lo;shape.points[1]=float2(hi.x,lo.y);
    shape.points[2]=hi;shape.points[3]=float2(lo.x,hi.y);
    if(hi.x+hi.y>1)shape=plane(shape,float3(-1,-1,1));
    float2 u=coordinates(whole,a),w=coordinates(whole,b),z=coordinates(whole,c);
    float2 mn=min(u,min(w,z)),mx=max(u,max(w,z));
    int2 start=max(0,(int2)floor(mn)),stop=min(int2(4,3),(int2)floor(mx)+1);
    // Edge signed distances are positive inside. The support function of
    // a unit square is 0.5*(|nx|+|ny|) in coordinates of the HDR grid.
    float2 e[3]={w-u,z-w,u-z};
    float3 nx=-float3(e[0].y,e[1].y,e[2].y);
    float3 ny=float3(e[0].x,e[1].x,e[2].x);
    float winding=Cross(w-u,z-u)>=0?1:-1;
    nx*=winding;ny*=winding;
    float3 origin=-(nx*float3(u.x,w.x,z.x)+ny*float3(u.y,w.y,z.y));
    float3 er=2e-5*(1+abs(origin)+abs(nx)*4+abs(ny)*3);
    if(any(nx*2+ny*1.5+origin+abs(nx)*2+abs(ny)*1.5 < -er))return 0;
    float3 radius=.5*(abs(nx)+abs(ny));
    float3 sum=0;
    [loop]for(int y=start.y;y<stop.y;++y)[loop]for(int x=start.x;x<stop.x;++x){
        uint cell=y*5+x;
        float2 q=u-int2(x,y),ex=w-u,ey=z-u;
        float3 side=nx*(x+.5)+ny*(y+.5)+origin;
        if(any(side+radius < -er))continue;
        if(all(lo==0)&&all(hi==1)){
            if(all(side-radius > er)){
                float det=Cross(ex,ey);
                if(abs(det)>1e-9){
                    float2 off=.5-q;
                    float2 uv=saturate(float2(Cross(off,ey),Cross(ex,off))/det);
                    float3 rgb=.25*(cornerRGB[cell]+cornerRGB[cell+1]+cornerRGB[cell+5]+cornerRGB[cell+6]);
                    sum+=rgb/abs(det)*Weight(v,a+(b-a)*uv.x+(c-a)*uv.y,delta+sgn*uv,sz,etaAl,kAl,.04).rgb;
                }
                continue;
            }
            sum+=fastCell(q,ex,ey,cell,a,b-a,c-a,delta,sgn,sz,v);
            continue;
        }
        Polygon poly=shape;float3 one=float3(0,0,1);
        float3 xx=float3(ex.x,ey.x,q.x),yy=float3(ex.y,ey.y,q.y);
        poly=plane(poly,xx);poly=plane(poly,one-xx);poly=plane(poly,yy);poly=plane(poly,one-yy);
        sum+=cellIntegral(poly,q,ex,ey,cell,a,b-a,c-a,delta,sgn,sz,v);
    }
    return sum;
}
[numthreads(32*SOLAR_WAVES,1,1)]
void CS(uint3 id:SV_GroupID,uint threadIndex:SV_GroupIndex){
    uint lane=threadIndex%32,wave=threadIndex/32;
    uint pix=(rowStart+id.y)*width+id.x;
    if(gb[5*pix].w!=1){
        if(!threadIndex){
            output[pix]=0;
        }
        return;
    }
    float4 T=gb[5*pix+1],B=gb[5*pix+2],N=gb[5*pix+3],V=gb[5*pix+4];
    float3 v=normalize(toLocal(V.xyz,T.xyz,B.xyz,N.xyz));
    float2 center=frac(float2(T.w,B.w))*1024,sz=float2(N.w,V.w);
    float3 sum=0;
    float3 middle=toLocal(illumination[40].xyz,T.xyz,B.xyz,N.xyz);
    float radius=illumination[40].w;
    if(v.z>0 && middle.z>=-radius){
        if(threadIndex<20){
            float3 dir=toLocal(illumination[lane].xyz,T.xyz,B.xyz,N.xyz);
            vertices[lane]=normalize(v+dir).xy;cornerRGB[lane]=illumination[20+lane].xyz;
        }
        GroupMemoryBarrierWithGroupSync();
        float2 p=normalize(v+middle).xy;
        float r=2*radius/max(length(v+middle),1e-8)+1e-5;
        float4 box=float4(p-r,p+r);
        float4 allNormals=illumination[41];
        if(all(allNormals.xy<=box.zw)&&all(allNormals.zw>=box.xy)){
            SunChart whole;whole.p=.5*(vertices[7]+vertices[12]);
            whole.dx=.25*(vertices[8]+vertices[13]-vertices[6]-vertices[11]);
            whole.dy=vertices[12]-vertices[7];whole.xy=float2(2,1.5);
            float det=Cross(whole.dx,whole.dy);whole.inv=rcp(det);
            float2 halfbox=2*abs(whole.dx)+1.5*abs(whole.dy)+1e-5;
            box.xy=max(box.xy,whole.p-halfbox);
            box.zw=min(box.zw,whole.p+halfbox);
            int2 first=(int2)floor((center-sz)/8),end=(int2)ceil((center+sz)/8);
            int2 span=end-first;
            [loop]for(uint idx=wave;idx<uint(span.x*span.y);idx+=SOLAR_WAVES){
                int2 tile=first+int2(idx%span.x,idx/span.x);
                float4 bound=boundAt(tile,3);
                if(any(bound.xy>box.zw)||any(bound.zw<box.xy))continue;
                [unroll]for(uint k=0;k<2;k++){
                    int2 cell=8*tile+int2(lane&7,(lane>>3)+4*k);
                    float2 lo=saturate(center-sz-cell),hi=saturate(center+sz-cell);
                    if(any(lo>=hi))continue;
                    float4 bb=boundAt(cell,0);if(any(bb.xy>box.zw)||any(bb.zw<box.xy))continue;
                    float2 A=loadNormal(cell),b=loadNormal(cell+int2(1,0)),c=loadNormal(cell+int2(0,1)),d=loadNormal(cell+1);
                    [loop]for(int upper=0;upper<2;upper++){
                        float2 aa=upper?d:A,b1=upper?c:b,c1=upper?b:c;
                        Regularize(b,aa,b1,c1,upper!=0);
                        if(any(min(aa,min(b1,c1))>box.zw)||any(max(aa,max(b1,c1))<box.xy))continue;
                        sum+=integrateFace(aa,b1,c1,upper?1-hi:lo,upper?1-lo:hi,
                            float2(cell)-center+upper,upper?-1:1,sz,v,whole);
                    }
                }
            }
        }
    }
    sum=WaveActiveSum(sum);
    if(!lane){
        waveTotals[wave]=sum;
    }
    GroupMemoryBarrierWithGroupSync();
    if(threadIndex==0){
        [unroll]for(uint k=1;k<SOLAR_WAVES;k++){
            sum+=waveTotals[k];
        }
    }
    if(!threadIndex){
        output[pix]=float4(sum,1);
    }
}
