// The host binds a material-only angular inverse index (no camera or light state).
StructuredBuffer<uint> cOffsets : register(t3);
StructuredBuffer<uint> cIds : register(t4);

// Restore the patched angular polygon vertices from neighboring halfplanes.
// add a guard band before testing inclusion in a material bin's baked halo.
bool CGetBox(FastLampShape s, out float4 extent) {
#if SIX_CHORDS
    extent = s.contourBox;
    return s.valid != 0;
#else
    float4 crossDet = s.nx * s.ny.yzwx - s.ny * s.nx.yzwx;
    if (any(abs(crossDet) < 1e-10)) {
        extent = 0;
        return false;
    }
    float4 px = (s.ny * s.offset.yzwx - s.offset * s.ny.yzwx) / crossDet + s.origin.x;
    float4 py = (s.offset * s.nx.yzwx - s.nx * s.offset.yzwx) / crossDet + s.origin.y;
    extent = float4(min(min(px.x, px.y), min(px.z, px.w)), min(min(py.x, py.y), min(py.z, py.w)),
                    max(max(px.x, px.y), max(px.z, px.w)), max(max(py.x, py.y), max(py.z, py.w))) +
             float4(-2e-5, -2e-5, 2e-5, 2e-5);
    return true;
#endif
}
void CLoadFace(int2 cell, uint side, out float2 a, out float2 b, out float2 c) {
    float2 anchor = loadNormal(cell + int2(1, 0)), other = loadNormal(cell + int2(0, 1));
    a = side ? loadNormal(cell + 1) : loadNormal(cell);
    b = side ? other : anchor;
    c = side ? anchor : other;
    AuthorRichRegularize(anchor, a, b, c, side != 0);
}
float4 CEvaluateFace(FastLampShape s, Query q, int2 cell, uint side, float2 center, float2 sigma,
                     float4 box, out bool active) {
    active = false;
    float2 lo = saturate(center - sigma - cell), hi = saturate(center + sigma - cell);
    if (any(lo >= hi)) return 0;
    float2 p0, p1, p2;
    CLoadFace(cell, side, p0, p1, p2);
    if (any(min(p0, min(p1, p2)) > box.zw) || any(max(p0, max(p1, p2)) < box.xy)) return 0;
    active = true;
    return FastLampFace(s, q, p0, p1, p2, (center - float2(cell)) - side, side ? -1 : 1, sigma,
                        side ? 1 - hi : lo, side ? 1 - lo : hi, etaAl, kAl, .04);
}
float4 CScan(FastLampShape s, Query q, float2 center, float2 sigma, float4 box, uint lane) {
    uint worker = lane >> 5;
    lane &= 31;
    int2 start = (int2)floor((center - sigma) / 8), end = (int2)ceil((center + sigma) / 8);
    float4 sum = 0;
    [loop] for (int y = start.y; y < end.y; y++)[loop] for (int x = start.x; x < end.x; x++) {
        if (THREAD_WAVES > 1 &&
            ((uint)((y - start.y) * (end.x - start.x) + x - start.x) % THREAD_WAVES) != worker)
            continue;
        int2 tile = int2(x, y);
        float4 bnd = boundAt(tile, 3);
        if (any(bnd.xy > box.zw) || any(bnd.zw < box.xy)) continue;
        [unroll] for (uint i = 0; i < 2; i++) {
            int2 cell = tile * 8 + int2(lane & 7, (lane >> 3) + 4 * i);
            [loop] for (uint side = 0; side < 2; side++) {
                bool active;
                float4 face = CEvaluateFace(s, q, cell, side, center, sigma, box, active);
                sum += face;
            }
        }
    }
    return sum;
}
uint CSelectBit(uint word, uint rank) {
    uint i = 0;
    [unroll] for (uint step = 16; step > 0; step >>= 1) {
        uint mask = (1u << step) - 1, n = countbits(word & mask);
        if (rank >= n) {
            rank -= n;
            word >>= step;
            i += step;
        }
    }
    return i;
}
bool CAngleIntersects(FastLampShape shape, int2 uv) {
    float2 cen = (float2(uv) + .5) * (.64 / C_ANGLE) - .32 - shape.origin;
    float4 maximum = cen.x * shape.nx + cen.y * shape.ny + shape.offset +
                     (abs(shape.nx) + abs(shape.ny)) * (.32 / C_ANGLE + .000004);
#if SIX_CHORDS
    maximum = cen.x * shape.nx + cen.y * shape.ny + shape.contourSupport +
              (abs(shape.nx) + abs(shape.ny)) * (.32 / C_ANGLE + .000004);
#endif
    return all(maximum >= 0);
}
// Both 32-microtile halves reuse the same header loads for each angular cell.
void CFetchBoth(uint slot, uint lane, bool2 live, inout uint2 bits) {
    uint lo = cOffsets[slot], hi = cOffsets[slot + 1], mask = 1u << lane, base = cOffsets[slot + 2];
    if (live.x && (lo & mask)) {
        bits.x |= cIds[base + countbits(lo & (mask - 1))];
    }
    if (live.y && (hi & mask)) {
        bits.y |= cIds[base + countbits(lo) + countbits(hi & (mask - 1))];
    }
}
float4 CDualBits(Query q, FastLampShape shape, float2 center, float2 sigma, float4 box, float4 extent,
                 uint thread) {
    uint worker = thread >> 5, lane = thread & 31;
    int2 m0 = (int2)floor((center - sigma) / 32), m1 = (int2)ceil((center + sigma) / 32);
    int2 uv0 = (int2)floor(center - sigma), uv1 = (int2)ceil(center + sigma);
    int2 a = clamp(int2(floor((extent.xy + .32) * (C_ANGLE / .64))), 0, C_ANGLE - 1);
    int2 b = clamp(int2(floor((extent.zw + .32) * (C_ANGLE / .64))), 0, C_ANGLE - 1);
    uint acols = b.x - a.x + 1, acells = acols * (b.y - a.y + 1), amask[2], alist[2];
    [unroll] for (uint hs = 0; hs < 2; hs++) {
        uint rank = lane + 32 * hs;
        int2 acell = a + int2(rank % acols, rank / acols);
        alist[hs] = (acell.y * C_ANGLE + acell.x) * 1024;
        amask[hs] = WaveActiveBallot(rank < acells && CAngleIntersects(shape, acell)).x;
    }
    const float4 tight = float4(max(box.xy, extent.xy), min(box.zw, extent.zw));
    float4 sum = 0;
    uint cols = m1.x - m0.x, nmacro = cols * (m1.y - m0.y);
    [loop] for (uint mi = worker; mi < nmacro; mi += THREAD_WAVES) {
        int2 mac = m0 + int2(mi % cols, mi / cols);
        float4 big = boundAt(mac, 5);
        if (any(big.xy > tight.zw) || any(big.zw < tight.xy)) continue;
        uint2 wrap = asuint(mac) & 31;
        uint loc = wrap.y * 32 + wrap.x;
        int2 base = mac * 32 + 4 * int2(lane & 7, lane >> 3);
        bool2 live;
        [unroll] for (uint h = 0; h < 2; h++) {
            int2 c = base + int2(0, 16 * h);
            float4 mb = boundAt(c >> 2, 2);
            live[h] = all(c < uv1) && all(c + 4 > uv0) && all(mb.xy <= tight.zw) && all(mb.zw >= tight.xy);
        }
        if (!WaveActiveAnyTrue(any(live))) continue;
        uint2 bits = 0;
        if (acells <= 64) {
            [unroll] for (uint hs = 0; hs < 2; hs++) {
                uint mask = amask[hs];
                [loop] while (mask) {
                    uint j = firstbitlow(mask);
                    mask &= mask - 1;
                    CFetchBoth(3 * (WaveReadLaneAt(alist[hs], j) + loc), lane, live, bits);
                }
            }
        } else {
            [loop] for (int y = a.y; y <= b.y; y++)[loop] for (int x = a.x; x <= b.x;
                                                               x++) if (CAngleIntersects(shape, int2(x, y)))
                CFetchBoth(3 * ((y * C_ANGLE + x) * 1024 + loc), lane, live, bits);
        }
        uint n0 = countbits(bits.x), n = n0 + countbits(bits.y), prefix = WavePrefixSum(n),
             total = WaveActiveSum(n);
        [loop] for (uint j = 0; j < total; j += 32) {
            uint rank = min(j + lane, total - 1), owner = 0;
            [unroll] for (uint step = 16; step; step >>= 1) {
                uint test = owner + step;
                uint off = WaveReadLaneAt(prefix, test);
                if (off <= rank) owner = test;
            }
            uint sub = rank - WaveReadLaneAt(prefix, owner);
            uint l0 = WaveReadLaneAt(n0, owner);
            bool high = sub >= l0;
            uint2 masks = WaveReadLaneAt(bits, owner);
            uint id = CSelectBit(high ? masks.y : masks.x, high ? sub - l0 : sub);
            int2 cell = mac * 32 + 4 * int2(owner & 7, (owner >> 3) + (high ? 4 : 0)) +
                        int2((id >> 1) & 3, id >> 3);
            if (j + lane < total) {
                bool active;
                float4 f = CEvaluateFace(shape, q, cell, id & 1, center, sigma, tight, active);
                sum += f;
            }
        }
    }
    return sum;
}

float4 CIntegrate(Query q, FastLampShape shape, float3 cen, float3 ax, float3 ay, float2 center,
                  float2 sigma, float4 box, uint lane) {
#if SIX_CHORDS
    if (shape.valid) box = shape.contourBox;
#endif
    if (any(box.xy > .32) || any(box.zw < -.32)) return 0;
    float4 extent = box;
    if (!shape.valid || !CGetBox(shape, extent)) return CScan(shape, q, center, sigma, box, lane);
    if (any(extent.xy > .32) || any(extent.zw < -.32)) return 0;
    return CDualBits(q, shape, center, sigma, box, extent, lane);
}
