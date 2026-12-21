"""NumPy reference for panel transport (Sec. 5, S3.1) and sky reuse (S3.3)."""

from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist

import numpy as np


# Odd generators for the 4n-point union of the four shifted passes.
GENERATORS = {2048: 1307, 4096: 1435, 8192: 6961, 16384: 23679, 32768: 49531}


def normal_disk(view, center, radius):
    """Enclose the reflected array in projected normal space."""
    def chord(t):
        return 2 * np.sin(.5 * np.arcsin(t))

    d = np.linalg.norm(center)
    if d <= radius:
        return np.zeros(2), 1.
    bisector = np.asarray(view) + center / d
    length = np.linalg.norm(bisector)
    e = chord(radius / d)
    if length <= e:
        return np.zeros(2), 1.
    return bisector[:2] / length, chord(e / length) + 1e-4


def possible(view, center, radius, boxes):
    """Test [xmin,ymin,xmax,ymax] boxes after face and horizon checks."""
    xy, r = normal_disk(view, center, radius)
    bounds = np.asarray(boxes)
    nearest = np.clip(xy, bounds[:, :2], bounds[:, 2:])
    return np.any(np.linalg.norm(nearest - xy, axis=1) <= r)


def budget(active):
    """Per-pass sample count for the unblocked GPU queue."""
    if active <= 0:
        return 0
    n = 2048
    while active * (n // 2048) < 336 and n < 32768:
        n *= 2
    return n


def lattice_offsets(n, pass_index, shift):
    """Return offsets in units of three standard deviations. Keep n as divisor."""
    idx = 4 * np.arange(n, dtype=np.int64) + (0, 2, 1, 3)[pass_index]
    points = idx[:, None] * [1, GENERATORS[n]] % (4*n)
    u, v = ((points / (4*n) + shift) % 1).T
    angle = 2 * np.pi * v
    r = np.sqrt(-2 * np.log(np.maximum(u, 1e-12))) / 3
    xy = r[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    return xy[np.all(np.abs(xy) <= 1, axis=1)]


# The restricted lattices maximize the shortest dual length at n, not 4n.
SHADOW_GENERATORS = {32: 7, 64: 19, 128: 23, 192: 41, 256: 71, 384: 91,
                     512: 67, 768: 29, 1024: 271}


def shadow_budget(mass, radius, adaptive=False):
    """A retained box mass in [0,1] and a three-sigma half-width in texels."""
    if mass <= 0:
        return 0
    n = max(32, 1024 >> int(-np.log2(max(mass, 1/64))))
    if adaptive and (4*radius)**2 <= 554:
        return max(32, n // 2)
    if adaptive and (4*radius)**2 > 842:
        return n
    return n * 3 // 4 if n >= 256 else n


def shadow_samples(faces, uv, widths, bounds, shift, *, box=None,
                   pass_index=0, adaptive=False):
    """Return n, projected normals and optical multipliers for a blocked array.

    faces are texel_faces triangles. Supply conservative (lo, hi) bounds on the
    projected normals that can reflect the array, and optionally a tighter UV
    box in texels. The original n remains the divisor in panel_hits.
    """
    uv, widths, bounds = map(np.asarray, (uv, widths, bounds))
    footprint = np.array([uv-widths, uv+widths])
    lo, hi = footprint if box is None else np.clip(box, *footprint)
    # Separable proposal on z in [-3,3]. Invert its CDF after conditioning
    # on the UV box. Keep the old density even when moving the sample.
    a = 3.30549644
    extent = 3 / np.sqrt(9+a)
    z = (np.array([lo, hi]) - uv) * (3/widths)
    start, stop = .5 + .5*z / (np.sqrt(a + z*z) * extent)
    mass = np.prod(np.maximum(0, stop-start))
    n = shadow_budget(mass, max(widths), adaptive)
    if not n:
        return 0, np.empty((0, 2)), np.empty(0)
    i = 2*np.arange(n) + (pass_index & 1)
    lattice = np.column_stack((i, SHADOW_GENERATORS[n]*i + (pass_index >> 1)*n))
    u = start + (stop-start) * ((lattice/(2*n) + shift) % 1)
    w = (2*u-1)*extent
    samples = uv + widths * np.sqrt(a) * w / (3*np.sqrt(1-w*w))
    inv_density = mass * (2*a*extent**2/np.pi) / np.prod(1-w*w, axis=1)**1.5

    normals, weight = np.empty_like(samples), np.zeros(n)
    for corners, p in faces:
        # Both legs of a texel triangle are axis-aligned, with the same sign.
        origin = corners[0]
        sign = corners[1, 0] - origin[0]
        st = (samples-origin)*sign
        ids = np.flatnonzero((st >= 0).all(axis=1) & (st.sum(axis=1) <= 1))
        if not len(ids):
            continue
        edge = p[1:] - p[0]
        k = int(np.linalg.norm(edge[1]) >= np.linalg.norm(edge[0]))
        other = st[ids, 1-k]
        base = p[0] + other[:, None]*edge[1-k]
        lower, upper = sorted((np.array([lo[k], hi[k]])-origin[k])*sign)
        left, right = max(0, lower), np.minimum(1-other, upper)
        # Clip the varying coordinate to the intersection of two normal slabs.
        l, r = np.full(len(ids), left), right.copy()
        for d, slope in enumerate(edge[k]):
            if abs(slope) > 1e-8:
                x, y = (bounds[:, d, None]-base[:, d])/slope
                l, r = np.maximum(l, np.minimum(x, y)), np.minimum(r, np.maximum(x, y))
        span = right-left
        ratio = np.divide(np.maximum(0, r-l), span, out=np.ones_like(r), where=span>1e-6)
        t = np.where(span>1e-6, l+(st[ids, k]-left)*ratio, st[ids, k])
        normals[ids] = base + t[:, None]*edge[k]
        delta = samples[ids]-uv
        delta[:, k] = origin[k]+sign*t-uv[k]
        weight[ids] = ratio * inv_density[ids] * np.exp(-.5*((3*delta/widths)**2).sum(axis=1))
    keep = weight > 0
    return n, normals[keep], weight[keep]


def _hilbert(x, y, side):
    """Hilbert rank on a square grid, including the orientation of each panel."""
    rank = np.zeros_like(x)
    s = side // 2
    while s:
        rx, ry = (x & s) > 0, (y & s) > 0
        rank += s*s*((3*rx) ^ ry)
        u, v = np.where(rx, s-1-x, x), np.where(rx, s-1-y, y)
        x, y = np.where(ry, x, v), np.where(ry, y, u)
        s //= 2
    return rank


@lru_cache(maxsize=8)
def _layout(colors, radius):
    """Precompute a short tour once per light array, independently of hits."""
    rgb = np.reshape(colors, (16, 3))
    norm = np.linalg.norm(rgb, axis=1, keepdims=True)
    unit = rgb / np.where(norm>0, norm, 1)
    contrast = 1 - unit @ unit.T
    contrast[contrast < 1e-12] = 0
    ids = np.arange(16)
    xy = np.stack([ids%4, ids//4], axis=1)
    gap = np.linalg.norm(xy[:, None]-xy, axis=2) / (np.pi*radius)
    distance = contrast + gap*(1-contrast)
    if not np.any(contrast):
        order = np.argsort(_hilbert(*xy.T, 4))
    else:
        # Shortest cycle of sqrt(D), rooted at 0. Each subset lists panels 1..15.
        cost = np.sqrt(distance)
        mask = np.arange(1 << 15)
        dp = np.full((len(mask), 16), np.inf)
        parent = np.zeros(dp.shape, np.uint8)
        dp[0, 0] = 0
        count = np.array([m.bit_count() for m in range(1 << 15)])
        for size in range(1, 16):
            group = mask[count == size]
            for j in range(1, 16):
                bit = 1 << (j-1)
                rows = group[group & bit != 0]
                options = dp[rows ^ bit] + cost[j]
                parent[rows, j] = options.argmin(axis=1)
                dp[rows, j] = options.min(axis=1)
        remaining, j = int(mask[-1]), int(np.argmin(dp[-1]+cost[0]))
        path = []
        while remaining:
            path.append(j)
            remaining, j = remaining ^ (1 << (j-1)), int(parent[remaining, j])
        order = np.array([0, *min(path, path[::-1])])
    return order, contrast[np.ix_(order, order)], distance


def _boundaries(edges, contrast, k):
    """Shift a cut only inside its current panel, outside cuts first."""
    cuts = np.linspace(0, 1, k+1)
    for i in ([1, 3, 2] if k == 4 else range(1, k)):
        a, t, b = cuts[i-1:i+2]
        j = np.searchsorted(edges, t, side="right") - 1
        if edges[j] == t:
            continue
        left = np.diff(np.clip(edges, a, t))
        right = np.diff(np.clip(edges, t, b))
        slope = (left-right) @ contrast[j]
        if slope > 0:
            cuts[i] = max(edges[j], .5*(a+t))
        elif slope < 0:
            cuts[i] = min(edges[j+1], .5*(t+b))
    return cuts


def _visits(order, edges, cuts, u, distance=None):
    """Return panel IDs and the width of each visited stratum."""
    k = len(cuts)-1
    width = np.diff(cuts)
    a = np.searchsorted(cuts, u, side="right") - 1
    xi = min((u-cuts[a])/width[a], np.nextafter(1., 0.))
    offsets = xi if distance is None else (np.arange(2)[:, None] + (2*xi)%1)/2
    points = np.minimum(cuts[:-1] + width*offsets, np.nextafter(cuts[1:], 0))
    if distance is None:
        points[a] = u
        return order[np.searchsorted(edges, points, side="right")-1], width

    # Each bit chooses one half of a stratum. Complementary masks form the
    # same pair of groups, so only 2^(k-1) partitions have to be scored.
    h = int(2*xi)
    points[h, a] = u
    pairs = order[np.searchsorted(edges, points, side="right")-1]
    strata = np.arange(k)
    masks = (2*np.arange(1 << (k-1))[:, None] >> strata) & 1
    score = np.zeros(len(masks))
    i, j = np.triu_indices(k, 1)
    for bits in (masks, 1-masks):
        ids = pairs[bits, strata]
        score += distance[ids[:, i], ids[:, j]] @ (width[i]*width[j])
    bits = masks[score.argmax()]
    return pairs[bits ^ bits[a] ^ h, strata], width


@dataclass
class Hits:
    panel: np.ndarray       # row-major panel IDs
    uv: np.ndarray          # hit coordinates in each panel's unit square
    endpoint: np.ndarray    # relative to receiver
    rgb: np.ndarray         # c_i, already divided by the original budget
    emission: np.ndarray   # panel RGBs in row-major order
    radius: float           # enclosing disk in panel pitches

    def table(self):
        bins = np.zeros((16, 3))
        np.add.at(bins, self.panel, self.rgb)
        score = np.linalg.norm(bins, axis=1)
        q = score / score.sum() if score.any() else np.full(16, 1/16)
        return bins, q

    def visible(self, winner, test, rng, *, adaptive=False):
        """Use the receiver's four strata, or one to four paired strata at 4K."""
        bins, q = self.table()
        if not bins.any():
            return np.zeros(3)
        if q[winner] <= 0:
            raise ValueError("Winner has no probability at this receiver")

        order, contrast, distance = _layout(tuple(self.emission.flat), self.radius)
        edges = np.r_[0., np.cumsum(q[order])]
        edges /= edges[-1]
        k = 4
        if adaptive:
            s = bins.sum()/3
            k = 1 + np.count_nonzero(16*s/(1+s) > np.array([2, 6, 12]))
        cuts = _boundaries(edges, contrast, k)
        a = np.flatnonzero(order == winner)[0]
        u = min(rng.uniform(*edges[a:a+2]), np.nextafter(edges[a+1], 0.))
        visits, widths = _visits(order, edges, cuts, u, distance if adaptive else None)

        result = np.zeros(3)
        for j in np.unique(visits):
            count = np.count_nonzero(visits == j)
            portion = widths[visits == j].sum()
            ids = np.flatnonzero(self.panel == j)
            x, y = np.minimum((self.uv[ids]*4).astype(int), 3).T
            rank = _hilbert(4*(j%4)+x, 4*(j//4)+y, 16)
            ids = ids[rank.argsort(kind="stable")]
            alpha = self.rgb[ids].sum(axis=1)
            p = alpha / alpha.sum()
            phase = (rng.random() + np.arange(count)/count) % 1
            cdf = np.cumsum(p)
            picked = np.searchsorted(cdf/cdf[-1], phase, side="right")
            # Reuse visibility only for the identical hit index.
            for local, copies in zip(*np.unique(picked, return_counts=True)):
                i = ids[local]
                if test(self.endpoint[i]):
                    result += copies * portion/(count*q[j]) * self.rgb[i]/p[local]
        return result


def panel_hits(n, rays, optical, center, axes, half_size, pitch, emission):
    """Intersect local reflected rays with 4 x 4 panels facing the origin.

    The caller evaluates directions and nonnegative RGB optical weights on
    retained offsets. Supply a common RGB emission or one RGB per panel.
    """
    u, v = np.asarray(axes, dtype=float)
    if not np.allclose([u @ u, v @ v, u @ v], [1, 1, 0]) or not 0 < 2*half_size <= pitch:
        raise ValueError("Use orthonormal axes and positive, non-overlapping panels")
    rays = np.asarray(rays, dtype=float)
    optical = np.asarray(optical, dtype=float)
    emission = np.broadcast_to(emission, (16, 3))
    if (n <= 0 or len(rays) > n or rays.shape != optical.shape or rays.shape[1:] != (3,)
            or (optical < 0).any() or (emission < 0).any()):
        raise ValueError("Supply at most n rays, matching RGB weights and nonnegative radiances")
    normal = np.cross(u, v)
    denom = rays @ normal
    t = np.divide(center @ normal, denom, out=np.zeros(len(rays)), where=denom < -1e-7)
    points = t[:, None] * rays
    xy = (points - center) @ np.array([u, v]).T / pitch + 1.5
    ij = np.floor(xy + .5).astype(int)
    uv = .5 + (xy - ij) * (pitch / (2*half_size))
    hit = (t > 0) & np.all((ij >= 0) & (ij < 4) & (uv >= 0) & (uv <= 1), axis=1)
    j = ij[hit, 1] * 4 + ij[hit, 0]
    scale = min(2**14, 2**27 / n)
    weight = np.rint(optical[hit] * scale) / scale
    rgb = emission[j] * weight / n
    positive = rgb.sum(axis=1) > 0
    radius = np.sqrt(2)*(1.5 + half_size / pitch)
    return Hits(j[positive], uv[hit][positive], points[hit][positive], rgb[positive], emission, radius)


def _draw(weights, u):
    if not 0 <= u < 1:
        raise ValueError("Use a uniform variate in [0,1)")
    cdf = np.cumsum(weights)
    return int(np.searchsorted(cdf / cdf[-1], u, side="right"))


def receive(j, source, receiver, keep_u, fill_u):
    """Apply maximal coupling once, after ID-independent source selection."""
    if source[j] <= 0:
        raise ValueError("Panel was not drawn from the supplied source distribution")
    if keep_u * source[j] < receiver[j]:
        return j
    return _draw(np.maximum(receiver - source, 0), fill_u)


def sky_uv(shift):
    """256 unit-square Sobol samples, with a pair of uint32 digital shifts."""
    index = np.arange(256)
    gray = index ^ (index >> 1)
    bits = np.zeros((256, 2), dtype=np.uint32)
    x = y = 1 << 31
    for k in range(8):
        bits[(gray >> k) & 1 != 0] ^= np.array([x, y], dtype=np.uint32)
        x >>= 1
        y ^= y >> 1
    return ((bits ^ np.asarray(shift, dtype=np.uint32)) + .5) / 2**32


NORMAL = NormalDist()
MASS = NORMAL.cdf(3) - NORMAL.cdf(-3)


def sky_offsets(uv):
    """Inverse CDF for receiver offsets. Multiply each response by MASS**2."""
    return np.vectorize(NORMAL.inv_cdf)(NORMAL.cdf(-3) + MASS * np.asarray(uv)) / 3


def sky_sample(uv, rgb, u):
    """Export one initial UV reservoir. rgb includes the retained Gaussian mass."""
    scores = np.maximum(.01, np.asarray(rgb) @ [.2126, .7152, .0722])
    i = _draw(scores, u)
    return uv[i], scores.mean() / scores[i]


def sky_with_sun(local_rgb, imports, evaluate, sun_rgb):
    """Re-evaluate each imported unit-square sample in the receiver footprint."""
    total = np.sum(local_rgb, axis=0, dtype=float)
    for uv, weight in imports:
        total += weight * evaluate(uv)
    return total / (len(local_rgb) + len(imports)) + sun_rgb
