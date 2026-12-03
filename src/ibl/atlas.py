"""Bake and query a floating-point, periodic, light-independent material atlas."""
import argparse
from math import ceil, erf, sqrt

import numpy as np


HALF_WIDTHS = (0.5, 8, 16, 32, 64, 128, 256)
SPACINGS = (2, 4, 4, 8, 8, 16, 32)
RETAINED = erf(3 / sqrt(2)) ** 2
TRIANGLE_SAMPLES = ((1/6, 1/6), (2/3, 1/6), (1/6, 2/3), (1/3, 1/3))


def face_samples(normals, y, x):
    """Eight equal-weight samples on the two affine triangles of each texel."""
    h, w = normals.shape[:2]
    right, down = (x + 1) % w, (y + 1) % h
    a, b, c, d = normals[y, x], normals[y, right], normals[down, x], normals[down, right]
    for u, v in TRIANGLE_SAMPLES:
        yield (1-u-v)*a + u*b + v*c
        yield (1-u-v)*d + u*c + v*b


def partition(training, target):
    """Build deterministic median splits in projected-normal coordinates."""
    # Split the leaf with highest total squared deviation, so smooth regions
    # with many identical samples do not consume most of the parent budget.
    leaves = {0: training}
    nodes = {}
    def spread(points):
        return len(points) * points.var(axis=0).max()
    scores = {0: spread(training)}
    while len(leaves) < target:
        key = max(scores, key=scores.get)
        if scores[key] <= 1e-20:
            break
        points = leaves.pop(key)
        del scores[key]
        axis = int(points.var(axis=0).argmax())
        values = np.sort(points[:, axis])
        cuts = np.flatnonzero(values[1:] > values[:-1]) + 1
        split = cuts[np.argmin(abs(cuts-len(values)/2))]
        threshold = float(values[split])
        left, right = 2*key+1, 2*key+2
        nodes[key] = (axis, threshold, left, right)
        below = points[:, axis] < threshold
        for child, part in ((left, points[below]), (right, points[~below])):
            leaves[child] = part
            scores[child] = spread(part)
    labels = {key: i for i, key in enumerate(sorted(leaves))}
    def assign(points):
        result = np.empty(len(points), dtype=np.int32)
        def visit(key, indices):
            if key in labels:
                result[indices] = labels[key]
                return
            axis, threshold, left, right = nodes[key]
            below = points[indices, axis] < threshold
            visit(left, indices[below])
            visit(right, indices[~below])
        visit(0, np.arange(len(points)))
        return result
    return assign, len(labels)


def filter_axis(data, axis, support, spacing):
    """Periodic convolution of 2-texel-wide source cells, then subsample."""
    n = data.shape[axis]
    step = spacing // 2
    phase = (step-1)/2 - step//2
    radius = ceil((support+1)/2 + abs(phase))
    offsets = np.arange(-radius, radius+1)
    distances = (offsets+phase)*2
    factor = 3 / (sqrt(2)*support)
    weights = np.zeros(n)
    for offset, distance in zip(offsets, distances):
        lo, hi = max(-support, distance-1), min(support, distance+1)
        if lo < hi:
            weights[offset % n] += (erf(hi*factor)-erf(lo*factor))/2
    spectrum = np.fft.rfft(data, axis=axis)
    shape = [1] * data.ndim
    shape[axis] = spectrum.shape[axis]
    spectrum *= np.fft.rfft(weights).reshape(shape)
    field = np.fft.irfft(spectrum, n=n, axis=axis)
    return field.take(np.arange(step//2, n, step), axis=axis)


def bake(normals, clusters=16):
    """Input H×W×2 stores tangent-space unit-normal XY at periodic UV vertices."""
    normals = np.asarray(normals)
    if normals.ndim != 3 or normals.shape[-1] != 2:
        raise ValueError("expected H x W x 2 projected normals")
    h, w = normals.shape[:2]
    if min(h, w) < 2 or h & (h-1) or w & (w-1):
        raise ValueError("texture dimensions must be powers of two >= 2")
    if not np.issubdtype(normals.dtype, np.floating) or not np.isfinite(normals).all():
        raise ValueError("expected finite floating-point projected normals")
    if np.any(np.sum(normals.astype(float)**2, axis=-1) >= 1) or clusters < 1:
        raise ValueError("normal XY must lie inside the unit disk, clusters must be positive")
    # Train on bounded deterministic material samples. Accumulate final
    # statistics over every quadrature sample, including those outside training.
    cells = np.random.default_rng(0).choice(h*w, size=min(h*w, 4096), replace=False)
    training = np.concatenate(list(face_samples(normals, cells//w, cells%w)))
    assign, count = partition(training.astype(float), clusters)
    stats = np.zeros((count, 6))
    base = np.zeros((h//2, w//2, count, 3), dtype=np.float32)
    for start in range(0, h, 16):
        stop = min(h, start+16)
        y, x = np.mgrid[start:stop, :w]
        slab = base[start//2:stop//2].reshape(-1, 3)
        sites = (((y-start)//2)*(w//2) + x//2).ravel()
        for sample in face_samples(normals, y, x):
            points = sample.reshape(-1, 2).astype(float)
            ids = assign(points)
            px, py = points.T
            site_ids = sites*count + ids
            # Each source cell contains four texels and eight samples per texel.
            for j, values in enumerate((None, px, py, px*px, px*py, py*py)):
                stats[:, j] += np.bincount(ids, weights=values, minlength=count)
                if j < 3:
                    slab[:, j] += np.bincount(site_ids, weights=values, minlength=len(slab))/32
    mean = stats[:, 1:3] / stats[:, :1]
    cov = stats[:, 3:] / stats[:, :1] - mean[:, [0, 0, 1]]*mean[:, [0, 1, 1]]
    base[..., 1:] -= base[..., :1]*mean
    levels = [(s, cell) for s, cell in zip(HALF_WIDTHS, SPACINGS) if s <= min(h, w)/2]
    result = dict(format_version=np.array(1), size_xy=np.array([w, h]),
                  supports=np.array([s for s, _ in levels]), centers=mean, covariance=cov)
    for ix, (sx, cx) in enumerate(levels):
        horizontal = filter_axis(base, 1, sx, cx)
        for iy, (sy, cy) in enumerate(levels):
            layer = filter_axis(horizontal, 0, sy, cy)
            layer[layer[..., 0] < 1e-12] = 0
            result[f"layer_{iy}_{ix}"] = layer.astype(np.float32)
    return result


def footprint(atlas, uv_texels, half_widths):
    """Return each parent's mass and local projected-normal centroid."""
    uv = np.asarray(uv_texels, dtype=float)
    widths = np.asarray(half_widths, dtype=float)
    if (uv.shape != (2,) or widths.shape != (2,) or not np.isfinite(uv).all()
            or not np.isfinite(widths).all() or np.any(widths <= 0)):
        raise ValueError("expected finite UV and positive footprint half-widths")
    supports = atlas["supports"]
    coords = np.interp(widths, supports, np.arange(len(supports)))
    u, v = uv / atlas["size_xy"]
    record = np.zeros((len(atlas["centers"]), 3))
    def neighbors(t, limit):
        i = int(np.floor(t))
        f = t-i
        yield i, 1-f
        if f:
            yield min(i+1, limit-1), f
    for ix, wx in neighbors(coords[0], len(supports)):
        for iy, wy in neighbors(coords[1], len(supports)):
            layer = atlas[f"layer_{iy}_{ix}"]
            h, w = layer.shape[:2]
            x, y = u*w-.5, v*h-.5
            i, j = int(np.floor(x)), int(np.floor(y))
            for dy, b in enumerate((1-(y-j), y-j)):
                for dx, a in enumerate((1-(x-i), x-i)):
                    record += wx*wy*a*b*layer[(j+dy)%h, (i+dx)%w]
    mass = record[:, 0]
    centers = atlas["centers"] + np.divide(record[:, 1:], mass[:, None],
                                            out=np.zeros_like(record[:, 1:]), where=mass[:, None]>0)
    return mass*RETAINED/mass.sum(), centers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("normals", help="periodic H x W x 2 projected normals (.npy)")
    parser.add_argument("output", help="destination atlas (.npz)")
    parser.add_argument("--clusters", type=int, default=16)
    args = parser.parse_args()
    normals = np.load(args.normals, allow_pickle=False)
    np.savez(args.output, **bake(normals, args.clusters))
