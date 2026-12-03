"""Solid-angle mip generation and two-tap evaluation for distributed HDR IBL."""
import argparse
import math

import numpy as np

if __package__:
    from .atlas import footprint
else:
    from atlas import footprint


# Face index increases in the order +X, -X, +Y, -Y, +Z, -Z.
# Rows on each face form the horizontal, vertical and forward basis.
FACES = np.array([
    [[0,0,-1], [0,-1,0], [1,0,0]], [[0,0,1], [0,-1,0], [-1,0,0]],
    [[1,0,0], [0,0,1], [0,1,0]], [[1,0,0], [0,0,-1], [0,-1,0]],
    [[1,0,0], [0,-1,0], [0,0,1]], [[-1,0,0], [0,-1,0], [0,0,-1]]])


def pyramid(panorama, size=64):
    """Linear RGB panorama to cube with solid-angle-weighted mip levels."""
    env = np.asarray(panorama, dtype=float)
    if env.ndim != 3 or env.shape[-1] != 3 or min(env.shape[:2]) == 0:
        raise ValueError("expected nonempty H x W x 3 linear panorama")
    if not np.isfinite(env).all() or (env < 0).any():
        raise ValueError("expected finite nonnegative linear radiance")
    if size < 1 or size & (size-1):
        raise ValueError("cube size must be a power of two")
    h, w = env.shape[:2]
    centers = 2*(np.arange(size)+.5)/size-1
    x, y = np.meshgrid(centers, centers)
    plane = np.stack([x, y, np.ones_like(x)], axis=-1)
    faces = []
    for basis in FACES:
        d = plane @ basis
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        u = np.arctan2(d[..., 0], -d[..., 2])*w/(2*np.pi)-.5
        v = np.arccos(d[..., 1])*h/np.pi-.5
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        fx, fy = (u-i)[..., None], (v-j)[..., None]
        a = env[np.clip(j, 0, h-1), i%w]*(1-fx) + env[np.clip(j, 0, h-1), (i+1)%w]*fx
        b = env[np.clip(j+1, 0, h-1), i%w]*(1-fx) + env[np.clip(j+1, 0, h-1), (i+1)%w]*fx
        faces.append(a*(1-fy)+b*fy)
    levels = [np.stack(faces)]
    edges = np.linspace(-1, 1, size+1)
    x, y = np.meshgrid(edges, edges)
    primitive = np.arctan2(x*y, np.sqrt(1+x*x+y*y))
    omega = np.diff(np.diff(primitive, axis=0), axis=1)
    while size > 1:
        size //= 2
        weighted = levels[-1]*omega[None, ..., None]
        omega = omega.reshape(size, 2, size, 2).sum(axis=(1, 3))
        levels.append(weighted.reshape(6,size,2,size,2,3).sum(axis=(2,4))/omega[None,...,None])
    return levels


def chart(direction):
    k = np.argmax(abs(direction))
    face = 2*k + int(direction[k] < 0)
    coord = FACES[face] @ direction
    return face, coord[:2]/coord[2], coord[2]


def bilinear(cube, direction):
    face, uv, _ = chart(direction)
    size = cube.shape[1]
    pos = (uv+1)*size/2-.5
    cell = np.floor(pos).astype(int)
    f = pos-cell
    rgb = np.zeros(3)
    for dy, wy in enumerate((1-f[1], f[1])):
        for dx, wx in enumerate((1-f[0], f[0])):
            i, j = cell + (dx, dy)
            neighbor = face
            if not (0 <= i < size and 0 <= j < size):
                direction = np.array([(i+.5)*2/size-1, (j+.5)*2/size-1, 1]) @ FACES[face]
                neighbor, st, _ = chart(direction)
                i, j = np.clip(np.floor((st+1)*size/2).astype(int), 0, size-1)
            rgb += wx*wy*cube[neighbor, j, i]
    return rgb


def variance_lookup(levels, direction, variance):
    width2 = np.clip(1 + 12*max(0, variance), 1, levels[0].shape[1]**2)
    level = int(np.floor(.5*np.log2(width2)))
    f = (width2/(4**level)-1)/3
    return (1-f)*bilinear(levels[level], direction) + f*bilinear(levels[min(level+1,len(levels)-1)],direction)


def parent_taps(levels, h, vh, direction, view, cov, frame):
    face, chart_uv, den = chart(direction)
    scale = levels[0].shape[1]/2
    basis = FACES[face]
    chart_jacobian = scale/den * (basis[:2]-chart_uv[:, None]*basis[2])
    dh = np.array([[1,0,-h[0]/h[2]], [0,1,-h[1]/h[2]]])
    dr = 2*((dh @ view)[:,None]*h + vh*dh) @ frame
    jacobian = chart_jacobian @ dr.T
    covariance = np.array([[cov[0], cov[1]], [cov[1], cov[2]]])
    projected = jacobian @ covariance @ jacobian.T
    vals, axes = np.linalg.eigh(projected)
    delta = (axes[:,1] @ basis[:2]) * (den/scale)*math.sqrt(max(0, vals[1]-vals[0]))
    return .5*(variance_lookup(levels,direction-delta,vals[0]) + variance_lookup(levels,direction+delta,vals[0]))


def shade(atlas, levels, uv, widths, view=(0,0,1), frame=np.eye(3), roughness=.04, fresnel=None):
    """Shade in a local tangent frame. Optional fresnel(cos_theta) returns RGB."""
    view, frame = np.asarray(view, dtype=float), np.asarray(frame, dtype=float)
    if view.shape != (3,) or not np.isfinite(view).all() or np.linalg.norm(view) == 0:
        raise ValueError("expected finite nonzero local view")
    if frame.shape != (3,3) or not np.allclose(frame@frame.T, np.eye(3), atol=1e-6):
        raise ValueError("expected orthonormal frame rows (T,B,N) in environment space")
    if not np.isfinite(roughness) or roughness < 0:
        raise ValueError("expected nonnegative finite Smith roughness")
    view = view / np.linalg.norm(view)
    result = np.zeros(3)
    if view[2] <= 0:
        return result
    def smith_g1(z):
        return 2*z/(z+math.sqrt(z*z+roughness**2*max(0,1-z*z)))
    masses, centers = footprint(atlas, uv, widths)
    for m, q, cov in zip(masses, centers, atlas["covariance"]):
        hz = math.sqrt(max(0, 1-q@q))
        if m <= 0 or hz <= 0:
            continue
        h = np.array([q[0], q[1], hz])
        vh = view@h
        reflected = 2*vh*h-view
        if vh <= 0 or reflected[2] <= 0:
            continue
        optical = smith_g1(view[2])*smith_g1(reflected[2])*vh/(view[2]*hz)
        light = parent_taps(levels, h, vh, reflected@frame, view, cov, frame)
        result += m*optical*light*(1 if fresnel is None else fresnel(vh))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panorama", help="linear RGB panorama (.npy)")
    parser.add_argument("output", help="destination mip pyramid (.npz)")
    parser.add_argument("--size", type=int, default=64, help="base cube face resolution")
    args = parser.parse_args()
    levels = pyramid(np.load(args.panorama, allow_pickle=False), args.size)
    np.savez(args.output, **{f"mip_{i}": level.astype(np.float32) for i,level in enumerate(levels)})
