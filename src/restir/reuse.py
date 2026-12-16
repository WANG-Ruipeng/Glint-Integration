"""NumPy reference for panel transport (Sec. 5, S3.1) and sky reuse (S3.3)."""

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np


# Odd generators for the 4n-point union of the four shifted passes.
GENERATORS = {2048: 1307, 4096: 1435, 8192: 6961, 16384: 23679, 32768: 49531}


def possible(view, center, radius, boxes):
    """Test projected XY boxes [xmin,ymin,xmax,ymax] against a half-vector disk.

    All vectors are receiver-local. Call after face and horizon tests.
    """
    def chord(t):
        return 2 * np.sin(.5 * np.arcsin(t))

    d = np.linalg.norm(center)
    if d <= radius:
        return True
    bisector = np.asarray(view) + center / d
    length = np.linalg.norm(bisector)
    e = chord(radius / d)
    if length <= e:
        return True
    xy = bisector[:2] / length
    bounds = np.asarray(boxes)
    nearest = np.clip(xy, bounds[:, :2], bounds[:, 2:])
    return np.any(np.linalg.norm(nearest - xy, axis=1) <= chord(e / length) + 1e-4)


def budget(active):
    """Per-pass sample count for the paper's GPU queue."""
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


def _morton(x, y):
    # Spread the three low bits to address grids up to 8 x 8.
    def spread(i):
        return (i & 1) | ((i & 2) << 1) | ((i & 4) << 2)
    return spread(x) | (spread(y) << 1)


@dataclass
class Hits:
    panel: np.ndarray       # row-major panel IDs
    uv: np.ndarray          # hit coordinates in each panel's unit square
    endpoint: np.ndarray    # relative to receiver
    rgb: np.ndarray         # c_i, already divided by the original budget

    def table(self):
        bins = np.zeros((16, 3))
        np.add.at(bins, self.panel, self.rgb)
        score = np.linalg.norm(bins, axis=1)
        q = score / score.sum() if score.any() else np.full(16, 1/16)
        return bins, q

    def visible(self, winner, test, rng, visits=1, grid=1):
        """Test one receiver-local endpoint per visited cell. Winner must follow q."""
        if grid not in (1, 2, 4, 8) or visits < 1:
            raise ValueError("Use a positive visit count and a 1, 2, 4 or 8 cell grid")
        bins, q = self.table()
        if not bins.any():
            return np.zeros(3)
        if q[winner] <= 0:
            raise ValueError("Winner has no probability at this receiver")

        alpha = self.rgb.sum(axis=1)
        mass = bins.sum(axis=1)
        order = _morton(np.arange(16) % 4, np.arange(16) // 4)
        x, y = np.minimum((self.uv * grid).astype(int), grid - 1).T
        slot = order[self.panel] * grid**2 + _morton(x, y)
        weights = q[self.panel] * alpha / mass[self.panel]
        # Share the CDF between the winning interval and the cell lookup.
        edges = np.r_[0., np.cumsum(np.bincount(slot, weights, minlength=16*grid**2))]
        edges /= edges[-1]
        start = order[winner] * grid**2
        phase = rng.uniform(edges[start], edges[start + grid**2])
        draws = (phase + np.arange(visits) / visits) % 1
        visited, counts = np.unique(np.searchsorted(edges[1:], draws, side="right"),
                                    return_counts=True)

        result = np.zeros(3)
        for cell, count in zip(visited, counts):
            ids = np.flatnonzero(slot == cell)
            # Independent exponential race, restricted to positive masses.
            i = ids[np.argmin(rng.exponential(size=len(ids)) / alpha[ids])]
            j = self.panel[i]
            if test(self.endpoint[i]):
                result += self.rgb[i] * (mass[j] / (q[j] * alpha[i])) * (count / visits)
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
    return Hits(j[positive], uv[hit][positive], points[hit][positive], rgb[positive])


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
