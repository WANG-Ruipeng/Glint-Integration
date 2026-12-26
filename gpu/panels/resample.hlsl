// Point uses the full grid. Panel addresses the compact work list and
// fuses its initial sample into temporal reuse, then shades at spatial reuse.
#include "material.hlsli"
StructuredBuffer<float4> initialDraw : register(t4);
#if PANEL
StructuredBuffer<uint> fpIndices : register(t2);
#else
#include "point.hlsli"
#endif
#include "Rtxdi/DI/ReSTIRDIParameters.h"
#include "Rtxdi/Utils/RandomSamplerState.hlsli"

StructuredBuffer<float4> previousGb : register(t5);
// Previous camera followed by current camera; eye/focal, forward, right/cx, up/cy.
StructuredBuffer<float4> camera : register(t6);
RWStructuredBuffer<RTXDI_PackedDIReservoir> reservoirs : register(u1);
// The current and previous guides store RGB integrals and light-selection PMFs.
StructuredBuffer<float4> diGuide : register(t3);

struct RAB_Surface {
    float4 P, T, B, N, V;
    float linearDepth;
    uint guideOffset;
};

RAB_Surface RAB_EmptySurface() { return (RAB_Surface)0; }
bool RAB_IsSurfaceValid(RAB_Surface s) { return s.P.w == 1 && s.linearDepth > 0; }
float3 RAB_GetSurfaceNormal(RAB_Surface s) { return s.N.xyz; }
float RAB_GetSurfaceLinearDepth(RAB_Surface s) { return s.linearDepth; }
uint RAB_GetMaterial(RAB_Surface s) { return uint(s.P.w); }
bool RAB_AreMaterialsSimilar(uint lhs, uint rhs) { return lhs == rhs; }

int2 RAB_ClampSamplePositionIntoView(int2 pos, bool previousFrame) {
    return clamp(pos, int2(0, 0), int2(width, height) - 1);
}

RAB_Surface RAB_GetGBufferSurface(int2 pos, bool previousFrame) {
    RAB_Surface s = RAB_EmptySurface();
    // Temporal reprojection can also request positions outside the crop.
    if (any(pos < 0) || any(pos >= int2(width, height))) return s;
    uint i = 5 * (pos.y * width + pos.x);
    // Basic MIS re-evaluates winners on each actual source surface, including
    // the previous frame's reprojected neighbor, using that frame's guide.
    uint layer = (mode & 1u) ^ uint(previousFrame);
    s.guideOffset = 16 * ((layer * height + pos.y) * width + pos.x);
    s.P = previousFrame ? previousGb[i] : gb[i];
#if PANEL
    if (s.P.w == 1 && diGuide[s.guideOffset].w < 0) s.P.w = 0;
#endif
    s.T = previousFrame ? previousGb[i+1] : gb[i+1];
    s.B = previousFrame ? previousGb[i+2] : gb[i+2];
    s.N = previousFrame ? previousGb[i+3] : gb[i+3];
    s.V = previousFrame ? previousGb[i+4] : gb[i+4];
    uint c = previousFrame ? 0 : 4;
    s.linearDepth = dot(s.P.xyz - camera[c].xyz, camera[c+1].xyz);
    return s;
}

// The sixteen static panels have the same index and UV frame in every frame.
struct RAB_LightInfo { uint index; };
struct RAB_LightSample { float target; };
RAB_LightInfo RAB_EmptyLightInfo() { return (RAB_LightInfo)0; }
int RAB_TranslateLightIndex(uint index, bool toPreviousFrame) { return int(index); }
RAB_LightInfo RAB_LoadLightInfo(uint index, bool previousFrame) {
    RAB_LightInfo light;
    light.index = index;
    return light;
}
RAB_LightSample RAB_EmptyLightSample() { return (RAB_LightSample)0; }
RAB_LightSample RAB_SamplePolymorphicLight(RAB_LightInfo light, RAB_Surface s, float2 uv) {
    RAB_LightSample sample;
#if PANEL
    // Donor selection is independent of the panel ID.
    sample.target = 1.f;
#else
    // The 15% macro proposal gives every panel positive probability even when
    // the stochastic guide misses it. The UV density on each unit panel is 1.
    sample.target = diGuide[s.guideOffset + light.index].w;
#endif
    return sample;
}
float RAB_GetLightSampleTargetPdfForSurface(RAB_LightSample sample, RAB_Surface surface) {
    return sample.target;
}

// Match the four immediate neighbors considered by the local point and region
// estimators. RTXDI chooses the starting offset and applies its own tests/MIS.
static const float2 axialOffsets[4] = {float2(-1,0), float2(1,0), float2(0,-1), float2(0,1)};
#define RTXDI_DI_NEIGHBOR_OFFSETS_BUFFER axialOffsets
#define RTXDI_LIGHT_RESERVOIR_BUFFER reservoirs
// This direct-light reference has no occluder/shadow-ray term.
#define RTXDI_ALLOWED_BIAS_CORRECTION RTXDI_BIAS_CORRECTION_BASIC
#include "Rtxdi/DI/TemporalResampling.hlsli"
#include "Rtxdi/DI/SpatialResampling.hlsli"

RTXDI_ReservoirBufferParameters bufferParams() {
    const uint block = RTXDI_RESERVOIR_BLOCK_SIZE;
    RTXDI_ReservoirBufferParameters p = (RTXDI_ReservoirBufferParameters)0;
    p.reservoirBlockRowPitch = ((width + block - 1) / block) * block * block;
    p.reservoirArrayPitch = ((height + block - 1) / block) * p.reservoirBlockRowPitch;
    return p;
}
RTXDI_RuntimeParameters runtimeParams() {
    RTXDI_RuntimeParameters p = (RTXDI_RuntimeParameters)0;
    p.neighborOffsetMask = 3;
    p.frameIndex = mode;
    return p;
}
// Slots 0 and 1 are current-frame scratch. Slots 2 and 3 alternate complete
// spatial reservoirs; repeating a benchmark batch never reads its own output.
uint historySlot(uint frame) { return 2 + (frame & 1); }
#define DI_GROUP [numthreads(8,8,1)]
#define DI_PIXEL SV_DispatchThreadID

#if PANEL
// Source j ~ p. Keep it with probability min(1,q_j/p_j), otherwise
// redistribute the excess to (q-p)_+. All valid history donors have the
// same receiver marginal q after this map, regardless of donor choice.
// uvData is free in the discrete panel domain. Until the end of the frame
// it indexes the generating PMF (the current or previous 16-entry row).
float fpUnit(uint v) {return ((hash32(v)>>9)+.5f)/8388608.f;}
float4 fpReceive(inout RTXDI_DIReservoir r,RAB_Surface receiver,uint pixel) {
    if(!RTXDI_IsValidDIReservoir(r))return 0;
    uint j=RTXDI_GetDIReservoirLightIndex(r);
    uint src=r.uvData,dst=receiver.guideOffset;
    float p=diGuide[src+j].w;
    float q=diGuide[dst+j].w;
    uint key=hash32(seed+0x1b873593u)^hash32(pixel+0x54f32715u);
    if(fpUnit(key)*p>=q){
        float u=fpUnit(key^0xb913ce4bu);
        float cumulative=0.;
        uint pick=16;

        float deficit[16];
        [unroll] for(uint k=0;k<16;k++){
            deficit[k]=max(0.,diGuide[dst+k].w-diGuide[src+k].w);
            cumulative+=deficit[k];
        }
        float threshold=cumulative*u;
        cumulative=0.;
        [unroll] for(uint l=0;l<16;l++){
            cumulative+=deficit[l];
            if(cumulative>threshold&&pick==16)pick=l;
        }

        // Roundoff can exhaust the positive part when both PMFs nearly agree.
        if(pick>=16)pick=uint(initialDraw[pixel].x);
        j=pick;q=diGuide[dst+j].w;
    }
    r.lightData=j|RTXDI_DIReservoir_LightValidBit;
    r.uvData=dst;

    r.weightSum=1;
    r.targetPdf=1;

    return float4(j,q>0?rcp(q):0,q,r.M);
}

#endif

bool getPixel(inout uint3 id) {
#if PANEL
    uint item = (id.x >> 3) * 64 + id.y * 8 + (id.x & 7);
    if (item >= fpIndices[0]) return false;
    uint pixel = fpIndices[item + 1];
    id.xy = uint2(pixel % width, pixel / width);
    return true;
#else
    return all(id.xy < uint2(width, height));
#endif
}

#if !PANEL
DI_GROUP
void standardInitial(uint3 id : DI_PIXEL) {
    id.y += rowStart;
    if (any(id.xy >= uint2(width,height))) return;
    uint pixel = id.y * width + id.x;
    RAB_Surface s = RAB_GetGBufferSurface(id.xy, false);
    RTXDI_DIReservoir r = RTXDI_EmptyDIReservoir();
    if (RAB_IsSurfaceValid(s)) {
        float4 draw = initialDraw[pixel];
        float2 uv = panelPointUV(pixel, seed);
        // The pilot records the same PMF entry alongside its reciprocal.
        float target = draw.z;
        RTXDI_StreamSample(r, uint(draw.x), uv, 0.5, target, draw.y);
        RTXDI_FinalizeResampling(r, 1, r.M);
    }
    RTXDI_StoreDIReservoir(r, bufferParams(), id.xy, 0);
}

#endif
DI_GROUP
void standardTemporal(uint3 id : DI_PIXEL) {
    if (!getPixel(id)) return;
    RTXDI_ReservoirBufferParameters layout = bufferParams();
    RAB_Surface s = RAB_GetGBufferSurface(id.xy, false);
#if PANEL
    if (!RAB_IsSurfaceValid(s)) return;
    RTXDI_DIReservoir r = RTXDI_EmptyDIReservoir();
    uint pixel = id.y * width + id.x;
    RTXDI_StreamSample(r, uint(initialDraw[pixel].x), 0, 0.5, 1, 1);
    r.uvData = s.guideOffset;
    RTXDI_FinalizeResampling(r, 1, r.M);
#else
    RTXDI_DIReservoir r = RTXDI_LoadDIReservoir(layout, id.xy, 0);
#endif
    float3 previousRelative = s.P.xyz - camera[0].xyz;
    float previousDepth = dot(previousRelative, camera[1].xyz);
    if (smallLight && RAB_IsSurfaceValid(s) && previousDepth > 0) {
        float2 projected = float2(camera[2].w, camera[3].w) + camera[0].w *
            float2(dot(previousRelative, camera[2].xyz), -dot(previousRelative, camera[3].xyz)) / previousDepth;
        // Camera projection measures from pixel edges; RTXDI uses integer pixel centres.
        float3 motion = float3(projected - 0.5 - float2(id.xy), previousDepth - s.linearDepth);
        RTXDI_DITemporalResamplingParameters p = (RTXDI_DITemporalResamplingParameters)0;
        p.maxHistoryLength = 20;
        p.biasCorrectionMode = RTXDI_BIAS_CORRECTION_BASIC;
        p.depthThreshold = 0.1;
        p.normalThreshold = 0.95;
        RTXDI_RandomSamplerState rng = RTXDI_InitRandomSampler(id.xy, seed, RTXDI_DI_TEMPORAL_RESAMPLING_RANDOM_SEED);
        RAB_LightSample selected = RAB_EmptyLightSample();
        int2 previousPixel;
        r = RTXDI_DITemporalResampling(id.xy, s, r, rng, runtimeParams(), layout, motion,
            historySlot(mode - 1), p, previousPixel, selected);
    }
    RTXDI_StoreDIReservoir(r, layout, id.xy, 1);
}

DI_GROUP
void standardSpatial(uint3 id : DI_PIXEL) {
    if (!getPixel(id)) return;
    RTXDI_ReservoirBufferParameters layout = bufferParams();
    RAB_Surface s = RAB_GetGBufferSurface(id.xy, false);
#if PANEL
    if (!RAB_IsSurfaceValid(s)) { output[id.y*width + id.x] = 0; return; }
#endif
    RTXDI_DIReservoir r = RTXDI_LoadDIReservoir(layout, id.xy, 1);
    if (RAB_IsSurfaceValid(s)) {
        RTXDI_DISpatialResamplingParameters p = (RTXDI_DISpatialResamplingParameters)0;
        p.numSamples = 4;
        p.numDisocclusionBoostSamples = 4;
        p.samplingRadius = 1;
        p.biasCorrectionMode = RTXDI_BIAS_CORRECTION_BASIC;
        p.depthThreshold = 0.1;
        p.normalThreshold = 0.95;
        p.neighborOffsetSamplingMode = RTXDI_DI_NEIGHBOR_OFFSET_SAMPLING_MODE_LOW_DISCREPANCY;
        RTXDI_RandomSamplerState rng = RTXDI_InitRandomSampler(id.xy, seed, RTXDI_DI_SPATIAL_RESAMPLING_RANDOM_SEED);
        RAB_LightSample selected = RAB_EmptyLightSample();
        r = RTXDI_DISpatialResampling(id.xy, s, r, rng, runtimeParams(), layout, 1, p, selected);
    }
    {
#if PANEL
        float4 transported = fpReceive(r, s, id.y * width + id.x);
        RTXDI_StoreDIReservoir(r, layout, id.xy, historySlot(mode));
        float3 C = diGuide[s.guideOffset + uint(transported.x)].rgb;
        output[id.y * width + id.x] = float4(C * transported.y, any(C > 0) ? 1 : 0);
#else
        RTXDI_StoreDIReservoir(r, layout, id.xy, historySlot(mode));
        output[id.y * width + id.x] = RTXDI_IsValidDIReservoir(r)
            ? float4(RTXDI_GetDIReservoirLightIndex(r), RTXDI_GetDIReservoirInvPdf(r), r.targetPdf, r.M)
            : 0;
#endif
    }
}

#if !PANEL
DI_GROUP
void standardShade(uint3 id : DI_PIXEL) {
    id.y += rowStart;
    if (any(id.xy >= uint2(width,height))) return;
    RTXDI_DIReservoir r = RTXDI_LoadDIReservoir(bufferParams(), id.xy, historySlot(mode));
    float3 rgb = 0;
    if (RTXDI_IsValidDIReservoir(r)) {
        RAB_Surface s = RAB_GetGBufferSurface(id.xy, false);
        uint light = RTXDI_GetDIReservoirLightIndex(r);
        rgb = panelPointRadiance(light, RTXDI_GetDIReservoirSampleUV(r), s.P, s.T, s.B, s.N, s.V) *
              RTXDI_GetDIReservoirInvPdf(r);
    }
    output[id.y * width + id.x] = float4(rgb, 0);
}
#endif
