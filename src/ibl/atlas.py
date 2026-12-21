"""Mixed footprint quadrature. Build and query a periodic material atlas (S2.1)."""
import argparse
from math import erf, sqrt
from pathlib import Path

import numpy as np

if not __package__:
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.area.rectangle import projected_faces
from src.ibl.pack import decode, encode, layers, nearest, pack_normals, project


RETAINED = erf(3 / sqrt(2)) ** 2
TRIANGLE_SAMPLES = ((1/6, 1/6), (2/3, 1/6), (1/6, 2/3), (1/3, 1/3))


def face_samples(normals, y, x):
    """Eight equal-weight samples on the two affine triangles of each texel."""
    for a, b, c in projected_faces(normals, x, y):
        for u, v in TRIANGLE_SAMPLES:
            yield a + u*(b.astype(float)-a) + v*(c.astype(float)-a)


def cluster_ids(points,wu):
    q = .32 if wu else 1.
    warped = np.sign(points)*np.sqrt(np.minimum(1,abs(points)/q))
    i,j = ((warped+1)*256).astype(int).clip(0,511).T
    bins,inverse,counts = np.unique(j*512+i,return_inverse=True,return_counts=True)
    if wu:
        uv = (np.column_stack((bins%512,bins//512))+.5)/256-1
        prototypes = np.loadtxt(Path(__file__).with_name('prototypes.csv'),delimiter=',')
        return nearest(np.sign(uv)*q*uv**2,prototypes)[inverse]
    # Count-weighted k-means on occupied bin means.
    x = np.stack([np.bincount(inverse,a) for a in points.T],axis=1)/counts[:,None]
    centers = x[np.linspace(0,len(x)-1,min(len(x),128)).astype(int)]
    for _ in range(16):
        labels = nearest(x,centers)
        total = np.bincount(labels,counts,minlength=len(centers))
        sums = np.stack([np.bincount(labels,a*counts,minlength=len(centers)) for a in x.T],axis=1)
        np.divide(sums,total[:,None],out=centers,where=total[:,None]>0)
    return labels[inverse]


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


def partitions(i=0,groups=()):
    """The 266 unordered partitions of eight subclusters into six groups."""
    if len(groups)>6 or len(groups)+8-i<6:
        return
    if i==8:
        yield groups
        return
    for j,g in enumerate(groups):
        yield from partitions(i+1,groups[:j]+(g|(1<<i),)+groups[j+1:])
    yield from partitions(i+1,groups+(1<<i,))


PARTITIONS = np.array(list(partitions()))
SUBSETS = (np.arange(256)[:,None] >> np.arange(8)) & 1


def square(d):
    return d[:,[0,0,1]]*d[:,[0,1,1]]


def merge(children):
    """Choose the least-scatter partition and transport its first two moments."""
    p,d,c = children[:,0], children[:,1:3], children[:,3:]
    weights = SUBSETS*p
    mass = weights.sum(1)
    weights /= np.maximum(mass[:,None],1e-30)
    mean = weights @ d
    scatter = weights @ square(d)-square(mean)
    cost = mass*(scatter[:,0]+scatter[:,2])
    keep = PARTITIONS[cost[PARTITIONS].sum(1).argmin()]
    nodes = np.column_stack((mass,mean,weights @ c+scatter))[keep]
    # F and the tilt radius come from all eight children. D uses the six merged ones.
    F = (p @ (c+square(d)))[[0,1,1,2]].reshape(2,2)
    inv = np.linalg.pinv(F,rcond=1e-8,hermitian=True)
    radius2 = ((d @ inv)*d).sum(1)[p>0].max()
    D = nodes[:,0] @ square(nodes[:,1:3])
    return nodes,np.r_[inv[0],inv[1,1],radius2,D]


def bake(normals,*,wu=False,grid=512):
    """Input H x W x 2 projected normals. The paper uses a 512 x 512 base grid."""
    normals = np.asarray(normals,dtype=np.float32)
    if normals.ndim!=3 or normals.shape[-1]!=2 or not np.isfinite(normals).all():
        raise ValueError("expected finite H x W x 2 projected normals")
    h,w = normals.shape[:2]
    if min(h,w)<2 or h&(h-1) or w&(w-1) or grid<64 or grid&(grid-1):
        raise ValueError("expected power-of-two dimensions and grid >= 64")
    scale = .32 if wu else 1.
    if np.any((normals**2).sum(2)>=1) or abs(normals).max()>scale:
        raise ValueError("normal XY outside the disk or material encoding range")
    y,x = np.indices((h,w))
    points = np.stack(list(face_samples(normals,y,x)),axis=2).reshape(-1,2)
    labels = cluster_ids(points,wu)
    counts = np.bincount(labels,minlength=128)
    order = np.argsort(labels,kind='stable')
    # A short input axis repeats its texels across the corresponding grid cells.
    ny,nx = min(grid,h),min(grid,w)
    cells = ((y*ny//h)*nx+x*nx//w).repeat(8)
    centers = np.zeros((128,2))
    covariance = np.zeros((128,4),dtype='<f4')
    tilt = np.zeros((128,8),dtype='<f4')
    children = np.zeros((6,128,8),dtype='<f4')

    def fields():
        for k,idx in enumerate(np.split(order,np.cumsum(counts[:-1]))):
            if len(idx)==0:
                continue
            centers[k] = points[idx].mean(0)
            d = points[idx]-centers[k]
            children[:,k,:6],tilt[k,:7] = merge(split_children(d))
            # Subtract each tile's conditional mean before pooling residuals.
            for size in (16,32,64,128):
                t = 1024//size
                tile = (y.ravel()[idx//8]*t//h)*t+x.ravel()[idx//8]*t//w
                count = np.bincount(tile)
                sums = np.stack([np.bincount(tile,a) for a in d.T],axis=1)
                residual = d-sums[tile]/count[tile,None]
                covariance[k,:3] += square(residual).mean(0)/4
            f = np.array([np.bincount(cells[idx],a,minlength=ny*nx) for a in (None,*d.T)])
            field = f.reshape(3,ny,nx).astype('f')*(ny*nx/len(points))
            yield k,field.repeat(grid//ny,1).repeat(grid//nx,2)

    header,raw = project(fields(),centers,grid)
    book,codes = encode(raw,grid)
    blend = .660 if wu else min(1.,64*np.sqrt(covariance[:,0]+covariance[:,2]).mean())
    return dict(grid=grid,header=header,book=book,codes=codes,covariance=covariance,
                children=children,tilt=tilt,blend=blend,scale=scale,normals=pack_normals(normals,scale))


# Unit-sum projection on four translated Gaussians of standard deviation 0.7.
NODES = np.arange(4)-1.5
INVERSE = np.linalg.inv(np.exp(-.25*((NODES[:,None]-NODES)/.7)**2))


def stencil(grid,uv,widths):
    # The standard pitch is 2 in 1/1024 units. Smaller test grids scale accordingly.
    unit = 1024/grid
    ell = np.log2(np.maximum(1,np.asarray(widths)/(2.05*unit)))
    i,j = np.minimum(4,ell.astype(int))
    if i+j<3:
        i = int(np.clip(np.floor((4+ell[0]-ell[1])/2),0,3))
        j = 3-i
    _,_,start,h,w = next(x for x in layers(grid) if x[:2]==(i,j))
    size = np.array([w,h])
    pos = np.asarray(uv)*size/1024-.5
    first = np.floor(pos).astype(int)-1
    sites = (first[:,None]+np.arange(4))%size[:,None]
    sigma2 = (np.asarray(widths)*size/(3*1024))**2+.49
    distance = pos[:,None]-first[:,None]-np.arange(4)
    rhs = .7*np.sqrt(2/sigma2[:,None])*np.exp(-.5*distance**2/sigma2[:,None])
    weights = rhs @ INVERSE
    v = INVERSE.sum(1)
    weights += (1-weights.sum(1,keepdims=True))*v/v.sum()
    indices = start+sites[1,:,None]*w+sites[0]
    return indices.ravel(),np.outer(weights[1],weights[0]).ravel()


def footprint(atlas,uv,widths):
    """Decode first moments, interpolate, then divide by the positive mass."""
    indices,weights = stencil(int(atlas["grid"]),uv,widths)
    raw = atlas["codes"][indices].view('u1').reshape(16,32,4).transpose(0,2,1)
    records = decode(atlas["book"])[raw.reshape(16,128)]
    result = np.einsum('n,nki->ki',weights,records)
    header = atlas["header"]
    mass = np.maximum(0,result[:,0])*header[:,0]
    offset = result[:,1:]/np.maximum(result[:,:1],1e-20)
    centers = header[:,3:]+np.clip(offset,-1,1)*header[:,1:3]
    return RETAINED*mass/max(mass.sum(),1e-10),centers


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("normals",help="periodic H x W x 2 projected normals (.npy)")
    parser.add_argument("output",help="packed atlas with normal map (.npz)")
    parser.add_argument("--wu",action="store_true",help="use the paper's fixed Wu prototypes")
    args = parser.parse_args()
    np.savez(args.output,**bake(np.load(args.normals,allow_pickle=False),wu=args.wu))
