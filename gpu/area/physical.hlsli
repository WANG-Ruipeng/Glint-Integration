float2 LampFanHalf(float3 view, float3 lightPoint) {
    return normalize(view + normalize(lightPoint)).xy;
}

uint LampFanVisible(float3 center, float3 axisX, float3 axisY, out float3 points[6]) {
    const float3 corners[4] = {center - axisX - axisY, center + axisX - axisY, center + axisX + axisY,
                               center - axisX + axisY};
    uint count = 0;
    float3 a = corners[3];
    [unroll] for (uint i = 0; i < 4; ++i) {
        float3 b = corners[i];
        if ((a.z < 0 && b.z > 0) || (a.z > 0 && b.z < 0)) {
            float3 horizon = lerp(a, b, a.z / (a.z - b.z));
            horizon.z = 0;
            points[count++] = horizon;
        }
        if (b.z >= 0) points[count++] = b;
        a = b;
    }
    return count;
}

float4 LampFanIntegrand(Query q, float2 uv, float2 p0, float2 du, float2 dv, float2 delta, float signUV,
                        float2 sigma, float3 eta, float3 k, float alpha) {
    float2 p = p0 + uv.x * du + uv.y * dv;
    float3 h = float3(p, sqrt(max(0.0, 1 - dot(p, p))));
    float vh = dot(q.view, h);
    if (vh <= 0 || 2 * vh * h.z <= q.view.z || h.z <= 0) return 0;
    return AuthorRichWeight(q.view, p, signUV * uv - delta, sigma, eta, k, alpha);
}

float4 LampFanIntegrate(Query q, AuthorRichPolygon poly, float2 p0, float2 du, float2 dv, float2 delta,
                        float signUV, float2 sigma, float3 eta, float3 k, float alpha) {
    // Seven-point symmetric, degree-five Dunavant rule. The tabulated
    // weights sum to one; multiply the result by the UV triangle area.
    const float first[7] = {1.0 / 3.0,    .05971587179, .47014206411, .47014206411,
                            .79742698535, .10128650732, .10128650732};
    const float second[7] = {1.0 / 3.0,    .47014206411, .05971587179, .47014206411,
                             .10128650732, .79742698535, .10128650732};
    const float weights[7] = {.225,         .13239415279, .13239415279, .13239415279,
                              .12593918054, .12593918054, .12593918054};
    float4 sum = 0;
    float2 a = poly.points[0];
    for (uint i = 1; i + 1 < poly.count; ++i) {
        float2 ab = poly.points[i] - a, ac = poly.points[i + 1] - a;
        float area = 0.5 * AuthorRichCross(ab, ac);
        if (area <= 0) continue;
        float4 value = 0;
        [loop] for (uint s = 0; s < 7; ++s) {
            float2 uv = a + first[s] * ab + second[s] * ac;
            value += weights[s] * LampFanIntegrand(q, uv, p0, du, dv, delta, signUV, sigma, eta, k, alpha);
        }
        sum += area * value;
    }
    return sum;
}

void LampFanClipLine(float2 a, float2 b, float winding, float2 p0, float2 du, float2 dv,
                     inout AuthorRichPolygon poly) {
    float2 edge = b - a;
    float2 n = winding * float2(-edge.y, edge.x);
    float g = dot(n, p0 - a);
    float2 grad = float2(dot(n, du), dot(n, dv));
    float2 other = g + grad;
    if (max(g, max(other.x, other.y)) < 0)
        poly.count = 0;
    else if (min(g, min(other.x, other.y)) < 0)
        poly = AuthorRichPolygonClip(poly, float3(grad, g));
}

float4 LampFanFace(Query q, float3 cen, float3 ax, float3 ay, float2 p0, float2 p1, float2 p2, float2 delta,
                   float signUV, float2 sigma, float2 lo, float2 hi, float3 eta, float3 k, float alpha,
                   uint segments) {
    if (any(lo >= hi) || lo.x + lo.y >= 1 || segments == 0) return 0;
    float3 points[6];
    uint sides = LampFanVisible(cen, ax, ay, points);
    if (sides < 3) return 0;
    float3 center = 0;
    for (uint j = 0; j < sides; ++j) center += points[j];
    float2 anchor = LampFanHalf(q.view, center / sides);
    // Orientation of the rectangle in directional solid angle. Projection
    // into h.xy preserves this orientation on the visible hemisphere.
    float orient = sign(dot(cross(ax, ay), cen));
    if (orient == 0) return 0;
    AuthorRichPolygon domain = (AuthorRichPolygon)0;
    if (all(lo == 0) && all(hi == 1)) {
        domain.count = 3;
        domain.points[0] = 0;
        domain.points[1] = float2(1, 0);
        domain.points[2] = float2(0, 1);
    } else {
        domain.count = 4;
        domain.points[0] = lo;
        domain.points[1] = float2(hi.x, lo.y);
        domain.points[2] = hi;
        domain.points[3] = float2(lo.x, hi.y);
        if (hi.x + hi.y > 1) domain = AuthorRichPolygonClip(domain, float3(-1, -1, 1));
    }
    if (domain.count < 3) return 0;
    float2 du = p1 - p0, dv = p2 - p0;
    float2 lower = min(p0, min(p1, p2)), upper = max(p0, max(p1, p2));
    float4 total = 0;
    float3 start = points[sides - 1];
    float2 left = LampFanHalf(q.view, start);
    for (uint j = 0; j < sides; ++j) {
        float3 end = points[j];
        for (uint i = 1; i <= segments; ++i) {
            // Use the actual endpoint at the seam between two physical edges.
            float3 physical = (i == segments) ? end : lerp(start, end, float(i) / segments);
            float2 right = LampFanHalf(q.view, physical);
            float2 triLo = min(anchor, min(left, right)), triHi = max(anchor, max(left, right));
            float winding = sign(AuthorRichCross(left - anchor, right - anchor));
            if (winding != 0 && all(triHi >= lower) && all(triLo <= upper)) {
                AuthorRichPolygon poly = domain;
                LampFanClipLine(anchor, left, winding, p0, du, dv, poly);
                if (poly.count >= 3) LampFanClipLine(left, right, winding, p0, du, dv, poly);
                if (poly.count >= 3) LampFanClipLine(right, anchor, winding, p0, du, dv, poly);
                // Multiplicity of a signed fan also gives the correct polygon
                // indicator for concave images and an anchor outside the image.
                if (poly.count >= 3)
                    total += orient * winding *
                             LampFanIntegrate(q, poly, p0, du, dv, delta, signUV, sigma, eta, k, alpha);
            }
            left = right;
        }
        start = end;
    }
    return total;
}
float LampChordDeviation(float3 view, float3 a, float3 b) {
    // The true light directions on a straight physical segment trace the
    // shortest great-circle arc. For its unit-speed parameter t and h =
    // normalize(v+l), |h''| <= 1/s + 3/s^2, where s=min |v+l(t)|.
    // Linear interpolation on an arc of length theta has error <=
    // max|h''| theta^2 / 8. Projection onto xy cannot increase it.
    a = normalize(a);
    b = normalize(b);
    float chord = length(a - b), cosHalf = sqrt(max(0, 0.5 * (1 + dot(a, b))));
    if (cosHalf < 1e-5) return 2;
    float3 mid = (a + b) / (2 * cosHalf);
    // |mid-a|=|a-b|/sqrt(2*(1+cosHalf)); stable for very small lamps.
    float s = length(view + mid) - chord / sqrt(2 * (1 + cosHalf));
    if (s <= 0) return 2;
    // theta/chord = asin(chord/2)/(chord/2) <= 1/cos(theta/2).
    float thetaUpper = chord / cosHalf;
    return min(2, thetaUpper * thetaUpper * (s + 3) / (8 * s * s)) + 3e-6;
}

float4 LampChordFace(Query q, float3 cen, float3 ax, float3 ay, float2 p0, float2 p1, float2 p2,
                     float2 delta, float signUV, float2 sigma, float2 lo, float2 hi, float3 eta, float3 k,
                     float alpha, uint segments) {
    if (any(lo >= hi) || lo.x + lo.y >= 1 || segments == 0) return 0;
    float3 points[6];
    uint sides = LampFanVisible(cen, ax, ay, points);
    if (sides < 3) return 0;
    float orient = sign(dot(cross(ax, ay), cen));
    if (orient == 0) return 0;
    float2 p[6];
    for (uint j = 0; j < sides; ++j) p[j] = LampFanHalf(q.view, points[j]);
    // Convex at the coarse resolution is sufficient. Any local concavity
    // of the sampled true contour is handled by signed correction wedges.
    float2 e0 = p[sides - 2], e1 = p[sides - 1];
    for (uint j = 0; j < sides; ++j) {
        if (orient * AuthorRichCross(e1 - e0, p[j] - e1) < 0)
            return LampFanFace(q, cen, ax, ay, p0, p1, p2, delta, signUV, sigma, lo, hi, eta, k, alpha,
                               segments);
        e0 = e1;
        e1 = p[j];
    }
    AuthorRichPolygon domain = (AuthorRichPolygon)0;
    if (all(lo == 0) && all(hi == 1)) {
        domain.count = 3;
        domain.points[0] = 0;
        domain.points[1] = float2(1, 0);
        domain.points[2] = float2(0, 1);
    } else {
        domain.count = 4;
        domain.points[0] = lo;
        domain.points[1] = float2(hi.x, lo.y);
        domain.points[2] = hi;
        domain.points[3] = float2(lo.x, hi.y);
        if (hi.x + hi.y > 1) domain = AuthorRichPolygonClip(domain, float3(-1, -1, 1));
    }
    if (domain.count < 3) return 0;
    float2 du = p1 - p0, dv = p2 - p0;
    float2 lower = min(p0, min(p1, p2)), upper = max(p0, max(p1, p2));
    AuthorRichPolygon base = domain;
    uint active = 0, prev = sides - 1;
    for (uint j = 0; j < sides; ++j) {
        float2 a = p[prev], b = p[j];
        float2 edge = b - a, n = orient * float2(-edge.y, edge.x);
        float g = dot(n, p0 - a);
        float2 grad = float2(dot(n, du), dot(n, dv)), other = g + grad;
        float mn = min(g, min(other.x, other.y)), mx = max(g, max(other.x, other.y));
        if (segments > 1) {
            float radius = LampChordDeviation(q.view, points[prev], points[j]);
            float span = radius * length(edge);
            if (mx >= -span && mn <= span && all(max(a, b) + radius >= lower) &&
                all(min(a, b) - radius <= upper))
                active |= 1u << j;
        }
        if (mx < 0)
            base.count = 0;
        else if (mn < 0 && base.count >= 3)
            base = AuthorRichPolygonClip(base, float3(grad, g));
        prev = j;
    }
    float4 total = 0;
    if (base.count >= 3) total = LampFanIntegrate(q, base, p0, du, dv, delta, signUV, sigma, eta, k, alpha);
    while (active != 0) {
        uint j = firstbitlow(active);
        active &= active - 1;
        prev = j == 0 ? sides - 1 : j - 1;
        float2 anchor = p[prev];
        float2 left = LampFanHalf(q.view, lerp(points[prev], points[j], 1.0 / segments));
        for (uint i = 2; i <= segments; ++i) {
            float2 right = i == segments
                               ? p[j]
                               : LampFanHalf(q.view, lerp(points[prev], points[j], float(i) / segments));
            float2 triLo = min(anchor, min(left, right)), triHi = max(anchor, max(left, right));
            float winding = sign(AuthorRichCross(left - anchor, right - anchor));
            if (winding != 0 && all(triHi >= lower) && all(triLo <= upper)) {
                AuthorRichPolygon poly = domain;
                LampFanClipLine(anchor, left, winding, p0, du, dv, poly);
                if (poly.count >= 3) LampFanClipLine(left, right, winding, p0, du, dv, poly);
                if (poly.count >= 3) LampFanClipLine(right, anchor, winding, p0, du, dv, poly);
                if (poly.count >= 3)
                    total += orient * winding *
                             LampFanIntegrate(q, poly, p0, du, dv, delta, signUV, sigma, eta, k, alpha);
            }
            left = right;
        }
    }
    return total;
}
