#include "../area/surface.hlsli"
uint hash32(uint x){x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;return x^(x>>16);}

float3 panelCenter(uint light, float halfWidth)
{
    float3 aim = normalize(float3(1,-1.75,0));
    float3 axis = float3(0,0,1);
    float2 grid = float2(light & 3, light >> 2) - 1.5;
    return float3(-1,2,0) + 2.*halfWidth*(grid.x*axis + grid.y*cross(aim,axis));
}
