// Exact projected-normal leaf lookup for RTXDI Point.
uint undilate(uint m) {
    m=(m|(m>>1))&0x33333333u;m=(m|(m>>2))&0x0f0f0f0fu;return (m|(m>>4))&255u;
}
float area3(float2 a,float2 b,float2 c) {
    precise float2 d=a-c,e=b-c;precise float ar=d.x*e.y-d.y*e.x;return ar;
}
float faceDensity(float2 h,float2 a,float2 b,float2 c,float2 d,uint side,float2 delta,float scale,float2 sigma) {
    float2 p0=side?d:a,p1=side?c:b,p2=side?b:c;
    AuthorRichRegularize(b,p0,p1,p2,side!=0);
    float det=area3(p0,p1,p2);
    float inv=(det>=0?1:-1)/max(abs(det),1e-6);
    float2 uv=float2(area3(h,p2,p0),area3(h,p0,p1))*inv;
    if(any(uv<0)||uv.x+uv.y>1)return 0;
    float2 dtex=delta+(side?1-uv:uv)*scale;
    return all(abs(dtex)<=sigma)?abs(inv)*scale*scale*AuthorRichKernel(dtex,sigma):0;
}

float pointDensity(float2 uv,float2 sigma,float2 h) {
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

// Radiance with respect to uniform UV on one panel.
float3 panelPointRadiance(uint light, float2 uv, float4 P, float4 T, float4 B, float4 N, float4 V) {
    float3 aim=normalize(float3(1,-1.75,0)),axis=float3(0,0,1);
    float3 delta=panelCenter(light,halfSize)-P.xyz
        +halfSize*((2*uv.x-1)*axis+(2*uv.y-1)*cross(aim,axis));
    float3 world=normalize(delta),wi=toLocal(world,T.xyz,B.xyz,N.xyz);
    float3 view=normalize(toLocal(V.xyz,T.xyz,B.xyz,N.xyz)),halfway=normalize(wi+view);
    if(wi.z>0&&view.z>0&&dot(world,aim)<0){
        float D=pointDensity(frac(float2(T.w,B.w))*1024,float2(N.w,V.w),halfway.xy);
        float solid=4*halfSize*halfSize*abs(dot(world,aim))/dot(delta,delta);
        return 400*D*solid*AuthorRichFresnel(dot(view,halfway),etaAl,kAl)
            *(AuthorRichG1(view.z,.04)*AuthorRichG1(wi.z,.04)/(4*view.z));
    }
    return 0;
}

float2 panelPointUV(uint pixel, uint frameSeed) {
    uint sampleSeed=frameSeed^0x3399a4d1;
    return (float2(uint2(hash32(pixel^sampleSeed),hash32(pixel^sampleSeed^0x54a3dd35))>>9)+.5)/8388608.;
}
