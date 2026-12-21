"""Offline Gaussian filtering, shared moment codes and 15-bit normal storage (S2)."""
import numpy as np


def pack_normals(p, scale):
    """The two flags live on the upper-right vertex and use unquantized geometry."""
    b, d = p, np.roll(p, -1, 0)
    a, c = np.roll(b, 1, 1), np.roll(d, 1, 1)
    def singular(u, v):
        return (abs(u[...,0]*v[...,1]-u[...,1]*v[...,0]) < 1e-6).astype('<u4')
    x, y = np.moveaxis((np.rint(p*(16383/scale))+16383).astype('<u4'), 2, 0)
    return x | (y<<15) | (singular(a-c,b-c)<<30) | (singular(b-d,c-d)<<31)


def layers(n):
    """Yield level indices, node offset, height and width in row-major order."""
    offset = 0
    for j in range(5):
        for i in range(5):
            if i+j >= 3:
                h, w = n>>j, n>>i
                yield i, j, offset, h, w
                offset += h*w


def project(fields, centers, n):
    """Filter each occupied cluster separately. Bin mass and offsets before Lloyd fitting."""
    sizes = [n>>i for i in range(5)]
    axes = []
    for m in sizes:
        x = (np.arange(n)+.5)*m/n
        d = (x-np.arange(m)[:,None]-.5+m/2)%m-m/2
        kernel = np.exp(-.5*(d/.7)**2)
        axes.append((kernel/kernel.sum(1,keepdims=True)).astype('f'))
    filters = np.vstack(axes)
    starts = np.cumsum([0]+sizes)
    sites = sum(h*w for _,_,_,h,w in layers(n))
    raw = np.zeros((sites,128),dtype='<u2')
    header = np.zeros((128,5),dtype='<f4')
    header[:,3:] = centers
    for k, field in fields:
        image = filters @ field @ filters.T
        data = np.concatenate([image[:,starts[j]:starts[j+1],starts[i]:starts[i+1]].reshape(3,-1)
                               for i,j,*_ in layers(n)],axis=1)
        mass = data[0]
        header[k,0] = mass.max()
        delta = np.divide(data[1:],mass,out=np.zeros_like(data[1:]),where=mass>=.25*mass.max()/255**2)
        extent = np.maximum(1e-12,abs(delta).max(1))
        header[k,1:3] = extent
        m = np.rint(255*np.sqrt(mass/mass.max())).astype('<u2')
        d = np.sign(delta)*np.sqrt(abs(delta)/extent[:,None])
        x,y = np.rint(7*d+7).astype('<u2')
        raw[:,k] = m | (x<<8) | (y<<12)
    return header, raw


# The quantizer measures squared distance in normalized mass and first moments.
FACTOR = 49*.012


def decode(book):
    m = ((book & 65535).astype('f')/65535)**2
    d = np.stack(((book>>16)&255,book>>24),axis=1).astype('f')/127-1
    return np.column_stack((m,m[:,None]*d))


def nearest(x, centers):
    out = np.empty(len(x),dtype=np.int32)
    bias = (centers**2).sum(1)/2
    for i in range(0,len(x),4096):
        block = x[i:i+4096]
        out[i:i+len(block)] = (block @ centers.T-bias).argmax(1)
    return out


def encode(raw,n):
    hist = np.bincount(raw.ravel(),minlength=65536)
    keys = np.flatnonzero(hist)
    keys = keys[keys%256!=0]
    m = ((keys&255)/255)**2
    d = np.stack(((keys>>8)&15,keys>>12),axis=1)-7
    values = np.zeros((65536,3),dtype='f')
    values[keys] = np.column_stack((m,.012*m[:,None]*d*abs(d)))
    x, weight = values[keys], hist[keys]
    # Deterministic weighted Lloyd iterations with a fixed zero entry.
    centers = np.zeros((256,3),dtype='f')
    if len(x)<=255:
        centers[1:1+len(x)] = x
    else:
        centers[1:] = x[np.linspace(0,len(x)-1,255).astype(int)]
        for _ in range(12):
            ids = nearest(x,centers)
            count = np.bincount(ids,weights=weight,minlength=256)
            sums = np.stack([np.bincount(ids,weight*v,minlength=256) for v in x.T],axis=1)
            count[0] = 0
            np.divide(sums,count[:,None],out=centers,where=count[:,None]>0)
    mass = centers[:,0]
    delta = centers[:,1:]/np.maximum(FACTOR*mass[:,None],1e-20)
    a,b = np.rint(127*(1+delta.clip(-1,1))).astype('<u4').T
    book = np.rint(65535*np.sqrt(mass)).astype('<u4') | (a<<16) | (b<<24)
    centers = decode(book)
    centers[:,1:] *= FACTOR
    lookup = np.zeros(65536,dtype='u1')
    lookup[keys] = nearest(x,centers)
    labels = lookup[raw]
    # The four parity classes have no internal edges in the eight-neighbor stencil.
    for _,_,start,h,w in layers(n):
        src = raw[start:start+h*w].reshape(h,w,128)
        dst = labels[start:start+h*w].reshape(h,w,128)
        error = centers[dst]-values[src]
        for _ in range(3):
            for y,x in ((0,0),(0,1),(1,0),(1,1)):
                block = src[y::2,x::2]
                i,j,k = np.nonzero(block&255)
                if len(i)==0:
                    continue
                i,j = 2*i+y, 2*j+x
                target = values[src[i,j,k]]
                for dy in (-1,0,1):
                    for dx in (-1,0,1):
                        if dx or dy:
                            target -= (.16 if dx and dy else .4)*error[(i+dy)%h,(j+dx)%w,k]
                ids = nearest(target,centers)
                dst[i,j,k] = ids
                error[i,j,k] = centers[ids]-values[src[i,j,k]]
    # Four clusters k, k+32, k+64 and k+96 share one uint.
    codes = labels.reshape(-1,4,32).transpose(0,2,1).copy().view('<u4')
    return book, codes.reshape(-1,32)
