"""Mixed footprint quadrature (Sec. 4.1)."""
import argparse
import math

import numpy as np

if __package__:
    from .atlas import RETAINED, footprint
else:
    from atlas import RETAINED, footprint


# Face index increases in the order +X, -X, +Y, -Y, +Z, -Z.
# Rows on each face form the horizontal, vertical and forward basis.
FACES = np.array([
    [[0,0,-1], [0,-1,0], [1,0,0]], [[0,0,1], [0,-1,0], [-1,0,0]],
    [[1,0,0], [0,0,1], [0,1,0]], [[1,0,0], [0,0,-1], [0,-1,0]],
    [[1,0,0], [0,-1,0], [0,0,1]], [[-1,0,0], [0,-1,0], [0,0,-1]]])


def pyramid(panorama, size=512):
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
    a = bilinear(levels[level], direction)
    b = bilinear(levels[min(level+1, len(levels)-1)], direction)
    return (1-f)*a + f*b


def aluminium(cosine):
    n = np.array([1.65700097,.88012516,.52108439]) + 1j*np.array([9.22131490,6.26778707,4.83566175])
    t = np.sqrt(n**2-1+cosine**2)
    rs = (cosine-t)/(cosine+t)
    rp = (n**2*cosine-t)/(n**2*cosine+t)
    return (abs(rs)**2+abs(rp)**2)/2


def reflect(q, view, roughness, fresnel):
    hz = math.sqrt(max(0, 1-q@q))
    h = np.array([q[0], q[1], hz])
    vh = view@h
    reflected = 2*vh*h-view
    if hz <= 0 or vh <= 0 or reflected[2] <= 0:
        return None
    def smith(z):
        return 2*z/(z+math.sqrt(z*z+roughness**2*max(0,1-z*z)))
    g = smith(view[2])*smith(reflected[2])*vh/(view[2]*hz)
    gain = g*np.broadcast_to(1 if fresnel is None else fresnel(vh), 3)
    return reflected,h,vh,gain


def response(levels, q, view, cov, frame, roughness, fresnel, mass, parent_metric=None):
    """Return contribution, ranking score and the metric for child mip widths."""
    optical = reflect(q,view,roughness,fresnel)
    if mass<=0 or optical is None:
        return np.zeros(3), -1., np.zeros(3)
    reflected,h,vh,gain = optical
    hz = h[2]
    gain *= mass
    direction = reflected@frame
    if parent_metric is not None:
        light = variance_lookup(levels, direction, parent_metric @ cov)
        return gain*light, 0., parent_metric
    face, chart_uv, den = chart(direction)
    scale = levels[0].shape[1]/2
    basis = FACES[face]
    chart_jacobian = scale/den * (basis[:2]-chart_uv[:, None]*basis[2])
    dh = np.array([[1,0,-h[0]/h[2]], [0,1,-h[1]/h[2]]])
    dr = 2*((dh @ view)[:,None]*h + vh*dh) @ frame
    jacobian = chart_jacobian @ dr.T
    covariance = np.array([[cov[0], cov[1]], [cov[1], cov[2]]])
    projected = jacobian @ covariance @ jacobian.T
    # Child variance is 0.5 tr(J Lambda J^T), using this parent's J.
    gram = jacobian.T @ jacobian
    metric = np.array([.5*gram[0,0], gram[0,1], .5*gram[1,1]])

    # First-order shift for the optical factor (v dot h) / h_z.
    grad = (dh @ view)/vh - dh[:,2]/hz
    shift = jacobian @ covariance @ grad
    center = direction + (shift @ basis[:2])*(den/scale)
    vals, axes = np.linalg.eigh(projected)
    delta = (axes[:,1] @ basis[:2])*(den/scale)*math.sqrt(max(0, vals[1]-vals[0]))
    minus = variance_lookup(levels, center-delta, vals[0])
    plus = variance_lookup(levels, center+delta, vals[0])
    light = .5*(minus+plus)
    # The midpoint participates only in ranking, never in radiance.
    midpoint = variance_lookup(levels,center,vals.mean())
    edge, defect = plus-minus, midpoint-light
    return gain*light, (gain @ gain)*(edge @ edge+4*(defect @ defect)), metric


def distribute(children, tilt, center, local):
    """Change the child fractions without moving their weighted centroid."""
    z = local-center
    inv = tilt[[0,1,1,2]].reshape(2,2)
    D = tilt[[4,5,5,6]].reshape(2,2)
    t = inv @ z
    t /= np.sqrt(max(1, tilt[3]*(z@t)))
    d = children[:,1:3]
    return children[:,0]*np.maximum(0, 1+d@t), local+d-D@t


def winners(scores):
    """One parent from each lane's four entries."""
    return np.arange(32)+32*np.argmax(scores.reshape(4,32),axis=0)


def shade_sky(center_uv, half_extent, atlas, uv_response):
    """Eq. (3). Coordinates and three-sigma radii are in 1/1024 texture periods."""
    a,b = half_extent
    if min(a,b)<=0 or not np.isfinite([a,b,*center_uv]).all():
        raise ValueError("expected finite UV and positive footprint half-widths")
    t = np.clip([(a*b-32)/96,(min(a,b)-1)/3],0,1)
    w = np.prod(t*t*(3-2*t))
    result = w*np.asarray(atlas()) if w>0 else np.zeros(3)
    if w<1:
        i = np.arange(2048)
        nodes = (np.column_stack((i,(857*i)%2048))+.5)/2048
        # Degree-nine fit to the truncated Gaussian inverse CDF, in units of 3 sigma.
        h = (2*nodes-1)*np.sqrt(RETAINED)
        coef = [.41777137879811,.075811100657991,.002615789548155,-3.6668581853085e-4,
                -1.3714278699533e-5,3.3001230144941e-6,2.2205050732011e-7,
                -7.3413791996285e-8,5.675378097983e-9,-1.5654841922605e-10]
        offset = h*np.polynomial.polynomial.polyval(-np.log2(1-h*h),coef)
        samples = center_uv+offset*half_extent
        result += (1-w)*RETAINED*np.mean(uv_response(samples),axis=0)
    return result


def sample_normals(packed,scale,uv):
    """Interpolate the periodic affine triangles using the original regularization flags."""
    h,w = packed.shape
    pos = uv*[w/1024,h/1024]
    cell = np.floor(pos).astype(int)
    x,y = cell.T
    f = pos-cell
    upper = f.sum(1)>=1
    anchor = packed[y%h,(x+1)%w]
    def decode(word):
        return (np.stack((word&32767,(word>>15)&32767),1).astype(float)-16383)*(scale/16383)
    b = decode(anchor)
    c = decode(packed[(y+1)%h,x%w])
    p = decode(packed[(y+upper)%h,(x+upper)%w])
    t = np.where(upper[:,None],1-f,f)
    u,v = np.where(upper[:,None],t[:,::-1],t).T
    q = p+(b-p)*u[:,None]+(c-p)*v[:,None]
    singular = (anchor>>(30+upper))&1
    x = (u-v)*.000537284965911771
    y = (2-3*(u+v))*.0003102016197007
    return np.where(singular[:,None],b+np.column_stack((x,y)),q)


def shade(atlas, levels, uv, widths, view=(0,0,1), frame=np.eye(3), roughness=.04,
          fresnel=aluminium):
    """Shade one mixed footprint using the same sky and direct branches on all materials."""
    view, frame = np.asarray(view, dtype=float), np.asarray(frame, dtype=float)
    if view.shape != (3,) or not np.isfinite(view).all() or np.linalg.norm(view) == 0:
        raise ValueError("expected finite nonzero local view")
    if frame.shape != (3,3) or not np.allclose(frame@frame.T, np.eye(3), atol=1e-6):
        raise ValueError("expected orthonormal frame rows (T,B,N) in environment space")
    if not np.isfinite(roughness) or roughness < 0:
        raise ValueError("expected nonnegative finite Smith roughness")
    view = view / np.linalg.norm(view)
    if view[2] <= 0:
        return np.zeros(3)
    def direct(samples):
        q = sample_normals(atlas["normals"],atlas["scale"],samples)
        rgb = np.zeros((len(q),3))
        for i,p in enumerate(q):
            optical = reflect(p,view,roughness,fresnel)
            if optical is not None:
                light,_,_,gain = optical
                rgb[i] = gain*bilinear(levels[0],light@frame)
        return rgb

    def filtered():
        masses,centers = footprint(atlas,uv,widths)
        covariance = atlas["covariance"][:,:3]
        parents,scores = np.zeros((128,3)),np.full(128,-1.)
        metrics = np.zeros_like(parents)
        for k in np.flatnonzero(masses):
            parents[k],scores[k],metrics[k] = response(levels,centers[k],view,covariance[k],
                                                frame,roughness,fresnel,masses[k])
        children,tilt,means = atlas["children"],atlas["tilt"],atlas["header"][:,3:]
        blend = float(atlas["blend"])
        for k in winners(scores):
            if scores[k]<0:
                continue
            f,q = distribute(children[:,k],tilt[k],means[k],centers[k])
            fine = np.zeros(3)
            for j in np.flatnonzero(f):
                rgb,_,_ = response(levels,q[j],view,children[j,k,3:6],frame,
                                   roughness,fresnel,masses[k]*f[j],metrics[k])
                fine += rgb
            parents[k] += blend*(fine-parents[k])
        return parents.sum(0)

    return shade_sky(uv,widths,filtered,direct)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panorama", help="linear RGB panorama (.npy)")
    parser.add_argument("output", help="destination mip pyramid (.npz)")
    parser.add_argument("--size", type=int, default=512, help="base cube face resolution")
    args = parser.parse_args()
    levels = pyramid(np.load(args.panorama, allow_pickle=False), args.size)
    np.savez(args.output, **{f"mip_{i}": level.astype(np.float32) for i,level in enumerate(levels)})
