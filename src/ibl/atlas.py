"""Bake and query a floating-point, periodic, light-independent material atlas."""
import argparse
from math import erf, sqrt
from pathlib import Path

import numpy as np

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.area.rectangle import projected_faces


HALF_WIDTHS = (0.5, 8, 16, 32, 64, 128, 256)
SPACINGS = (2, 4, 4, 8, 8, 16, 32)
RETAINED = erf(3 / sqrt(2)) ** 2
TRIANGLE_SAMPLES = ((1/6, 1/6), (2/3, 1/6), (1/6, 2/3), (1/3, 1/3))


def face_samples(normals, y, x):
    """Eight equal-weight samples on the two affine triangles of each texel."""
    for a, b, c in projected_faces(normals, x, y):
        for u, v in TRIANGLE_SAMPLES:
            yield a + u*(b.astype(float)-a) + v*(c.astype(float)-a)


def cluster_ids(points):
    """Assign occupied bins to the fixed projected-normal prototypes (S2.1)."""
    xy = points.astype(np.float32)
    warped = np.sign(xy)*np.sqrt(np.minimum(1, abs(xy)/.32))
    i, j = ((warped+1)*256).astype(int).clip(0, 511).T
    bins, inverse = np.unique(j*512+i, return_inverse=True)
    uv = (np.column_stack((bins % 512, bins // 512)).astype('f')+.5)/256-1
    centers = np.sign(uv)*.32*uv**2
    nodes = np.loadtxt(Path(__file__).with_name('prototypes.csv'), delimiter=',', dtype='f')
    labels = np.empty(len(bins), int)
    for start in range(0, len(bins), 4096):
        block = centers[start:start+4096]
        labels[start:start+len(block)] = ((block[:, None]-nodes)**2).sum(2).argmin(1)
    return labels[inverse]


def axis_filter(n, widths, pitches):
    """Least-squares fit of integrated Gaussians in the linear position/width basis."""
    sites = [np.arange(p/2, n, p) for p in pitches]
    source = np.arange(1, n, 2)
    if len(widths) == 1:
        return [np.eye(n//2)*sqrt(RETAINED)]
    # Evaluate the periodic position inner products via cross-correlation.
    x = ((np.arange(4*n)/4+n/2) % n)-n/2
    hats = [np.fft.rfft(np.maximum(0, 1-abs(x)/p)) for p in pitches]
    def corr(a, b, u, v):
        offset = np.rint(4*(u[:, None]-v)).astype(int) % len(x)
        return np.fft.irfft(a*b.conj(), n=len(x))[offset]
    gram = np.zeros((len(widths), len(widths)))
    rhs = np.zeros((len(widths), len(x)))
    z, weights = np.polynomial.legendre.leggauss(12)
    integral = np.vectorize(erf, otypes=[float])
    for i, (lo, hi) in enumerate(zip(widths, widths[1:])):
        for t, w in zip((1+z)/2, weights/2):
            s = lo*(hi/lo)**t
            f = np.zeros(len(widths))
            f[i:i+2] = (hi-s, s-lo)
            f /= hi-lo
            # A two-texel source cell at distance x from the query.
            def cdf(a):
                return .5*integral(3/sqrt(2)*np.clip(a/s, -1, 1))
            kernel = cdf(x+1)-cdf(x-1)
            gram += w*np.log(hi/lo)*np.outer(f, f)
            rhs += w*np.log(hi/lo)*np.outer(f, kernel)
    G = np.block([[gram[i,j]*corr(hats[i], hats[j], u, v)
                   for j,v in enumerate(sites)] for i,u in enumerate(sites)])
    H = np.vstack([corr(h, np.fft.rfft(row), u, source)
                   for h,row,u in zip(hats,rhs,sites)])
    return np.split(np.linalg.solve(G, H), np.cumsum(list(map(len, sites)))[:-1])


def split_children(points):
    """Three median splits generate eight disjoint sets for a new material."""
    groups = [points]
    for _ in range(3):
        parts = []
        for g in groups:
            if len(g) > 1:
                axis = g.var(axis=0).argmax()
                g = g[np.argsort(g[:, axis], kind="stable")]
            parts.extend(np.array_split(g, 2))
        groups = parts
    rows = np.zeros((8, 6))
    for row, g in zip(rows, groups):
        if len(g):
            row[0] = len(g)/len(points)
            row[1:3] = g.mean(0)
            x,y = (g-row[1:3]).T
            row[3:] = np.array([x@x, x@y, y@y])/len(g)
    rows[:,1:3] -= rows[:,0] @ rows[:,1:3]
    return rows


def tilt_parameters(children):
    """Store inv(F), R squared and D in seven scalars (S2.1)."""
    f, d, cov = children[:,0], children[:,1:3], children[:,3:]
    D = d.T @ (f[:,None]*d)
    F = D + (f @ cov)[[0,1,1,2]].reshape(2,2)
    # Ignore unresolved axes on flat or rank-deficient synthetic materials.
    values, axes = np.linalg.eigh(F)
    reciprocal = np.divide(1., values, out=np.zeros(2), where=values>1e-16)
    inv = (axes*reciprocal) @ axes.T
    radius2 = ((d @ inv)*d).sum(1).max()
    return np.r_[inv[0],inv[1,1],radius2,D[0],D[1,1]]


def bake(normals, outdoor=False):
    """Input H×W×2 stores tangent-space unit-normal XY at periodic UV vertices."""
    normals = np.asarray(normals)
    if normals.ndim != 3 or normals.shape[-1] != 2:
        raise ValueError("expected H x W x 2 projected normals")
    h, w = normals.shape[:2]
    if min(h, w) < 2 or h & (h-1) or w & (w-1):
        raise ValueError("texture dimensions must be powers of two >= 2")
    if not np.issubdtype(normals.dtype, np.floating) or not np.isfinite(normals).all():
        raise ValueError("expected finite floating-point projected normals")
    if np.any(np.sum(normals.astype(float)**2, axis=-1) >= 1):
        raise ValueError("normal XY must lie inside the unit disk")
    y, x = np.indices((h,w))
    points = np.stack(list(face_samples(normals, y, x)), axis=2).reshape(-1, 2).astype(float)
    labels = cluster_ids(points)
    counts = np.bincount(labels, minlength=128)
    means = np.zeros((128, 2))
    cov = np.zeros((128, 2, 2))
    children = np.zeros((128, 8, 6))
    order = np.argsort(labels, kind="stable")
    for k, idx in enumerate(np.split(order, np.cumsum(counts)[:-1])):
        if len(idx):
            means[k] = points[idx].mean(0)
            d = points[idx]-means[k]
            cov[k] = d.T @ d/len(d)
            children[k] = split_children(d)
    # Four texels, eight subfaces each. Accumulate mass and mass-weighted offsets.
    base = np.zeros((h//2, w//2, 128, 3), dtype=np.float32)
    cells = ((y//2)*(w//2)+x//2).repeat(8)
    sites = cells*128+labels
    for j, values in enumerate((None, *(points-means[labels]).T)):
        base[..., j] = np.bincount(sites, weights=values, minlength=base[...,j].size).reshape(base.shape[:3])/32

    selection = slice(1,-1) if outdoor else slice(None)
    widths = np.array([s for s in HALF_WIDTHS[selection] if s <= min(h,w)/2])
    pitches = SPACINGS[selection][:len(widths)]
    if outdoor and len(widths) < 2:
        raise ValueError("the outdoor atlas requires at least 32 texels along each axis")
    fx = axis_filter(w, widths, pitches)
    fy = fx if h == w else axis_filter(h, widths, pitches)
    result = dict(size_xy=np.array([w,h]), supports=widths, centers=means, children=children,
                  tilt=np.array([tilt_parameters(c) for c in children]))
    # Estimate centroid variation at the fitted nodes, giving each width pair one vote.
    bound = np.zeros((128,2))
    np.maximum.at(bound, labels, abs(points-means[labels]))
    between = np.zeros_like(cov)
    for ix, ax in enumerate(fx):
        horizontal = base.transpose(2,3,0,1) @ ax.T
        for iy, ay in enumerate(fy):
            layer = (ay @ horizontal).transpose(2,3,0,1)
            layer[layer[...,0] < 1e-12] = 0
            # Project any overshoot from the signed fit into the observed cluster range.
            mass = layer[..., :1]
            layer[...,1:] = np.clip(layer[...,1:], -mass*bound, mass*bound)
            result[f"layer_{iy}_{ix}"] = layer.astype(np.float32)
            m = mass.reshape(-1,128)
            d = layer[...,1:].reshape(-1,128,2)/np.sqrt(np.maximum(m[...,None], 1e-30))
            between += np.einsum('nki,nkj->kij', d,d)/np.maximum(m.sum(0)[:,None,None],1e-30)
    eig, axes = np.linalg.eigh(cov-between/len(widths)**2)
    residual = (axes*np.maximum(0,eig[:,None,:])) @ axes.swapaxes(1,2)
    result["covariance"] = residual[:, (0,0,1), (0,1,1)]
    return result


def triangle(coords):
    """Three scale-grid vertices with alternating diagonals."""
    x,y = np.floor(coords).astype(int)
    a,b = np.subtract(coords, (x,y))
    c = min(a,b) if (x+y)%2 else max(0,a+b-1)
    for i,j,w in ((x,y,1-a-b+c), (x+1,y,a-c), (x,y+1,b-c), (x+1,y+1,c)):
        if w > 1e-15:
            yield i,j,w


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
    for ix, iy, weight in triangle(coords):
        layer = atlas[f"layer_{iy}_{ix}"]
        h, w = layer.shape[:2]
        x, y = u*w-.5, v*h-.5
        i, j = int(np.floor(x)), int(np.floor(y))
        for dy, b in enumerate((1-(y-j), y-j)):
            for dx, a in enumerate((1-(x-i), x-i)):
                record += weight*a*b*layer[(j+dy)%h, (i+dx)%w]
    mass = record[:, 0]
    centers = atlas["centers"] + np.divide(record[:, 1:], mass[:, None],
                                            out=np.zeros_like(record[:, 1:]), where=mass[:, None]>0)
    return mass*RETAINED/mass.sum(), centers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("normals", help="periodic H x W x 2 projected normals (.npy)")
    parser.add_argument("output", help="destination atlas (.npz)")
    parser.add_argument("--outdoor", action="store_true", help="use sky widths 8 through 128")
    args = parser.parse_args()
    normals = np.load(args.normals, allow_pickle=False)
    np.savez(args.output, **bake(normals, args.outdoor))
