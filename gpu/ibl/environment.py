"""Build the RGB9E5 cube used by the shader and independent reference inputs."""
from statistics import NormalDist
import numpy as np

def sample(env,d):
    h,w=env.shape[:2]
    u=np.arctan2(d[...,0],-d[...,2])*(w/(2*np.pi))-.5
    v=np.arccos(np.clip(d[...,1],-1,1))*(h/np.pi)-.5
    x=np.floor(u).astype(int); y=np.floor(v).astype(int)
    fx=(u-x)[...,None]; fy=(v-y)[...,None]
    top=env[y.clip(0,h-1),x%w]*(1-fx)+env[y.clip(0,h-1),(x+1)%w]*fx
    bot=env[(y+1).clip(0,h-1),x%w]*(1-fx)+env[(y+1).clip(0,h-1),(x+1)%w]*fx
    return top*(1-fy)+bot*fy

def solid(n):
    a=np.linspace(-1,1,n+1)
    x,y=np.meshgrid(a,a)
    prim=np.arctan2(x*y,np.sqrt(1+x*x+y*y))
    return np.diff(np.diff(prim,axis=0),axis=1)


def rgb9(x):
    # Shared exponent, rounded 9-bit channel mantissas.
    x = x.reshape(-1, 3)
    exponent = np.maximum(0, np.frexp(x.max(axis=1))[1] + 15)
    def mantissas():
        return np.rint(np.ldexp(x, 24-exponent[:, None])).astype("<u4")
    exponent += mantissas().max(axis=1) == 512
    values = mantissas()
    if exponent.max() > 31 or values.max() >= 512:
        raise ValueError("Room radiance out of range")
    return (values[:, 0] | (values[:, 1] << 9) | (values[:, 2] << 18)
            | (exponent.astype("<u4") << 27))


def prepare(path, work, reference):
    env = np.fromfile(path, "<f4", offset=8).reshape(512, 1024, 3)
    n = 512
    a, b = np.meshgrid((np.arange(n)+.5)*2/n-1, (np.arange(n)+.5)*2/n-1)
    one = np.ones_like(a)
    faces = [(one,-b,-a), (-one,-b,a), (a,one,b), (a,-one,-b), (a,-b,one), (-a,-b,-one)]
    block = np.empty((6, n, n, 3), "<f4")
    for i, xyz in enumerate(faces):
        d = np.stack(xyz, axis=-1)
        block[i] = sample(env, d / np.linalg.norm(d, axis=-1, keepdims=True))
    omega = solid(n)
    with (work/"cube9.bin").open("wb") as stream:
        np.array([n,10,6,3], "<u4").tofile(stream)
        while True:
            rgb9(block).tofile(stream)
            if n == 1:
                break
            n //= 2
            total = omega.reshape(n, 2, n, 2).sum((1, 3))
            weighted = block * omega[None, :, :, None]
            block = (weighted.reshape(6, n, 2, n, 2, 3).sum((2, 4)) /
                     total[None, :, :, None]).astype("<f4")
            omega = total
    if reference:
        np.pad(env, ((0,0),(0,0),(0,1))).tofile(work/"panorama.rgba")
        dist = NormalDist()
        lo, hi = dist.cdf(-3), dist.cdf(3)
        q = [dist.inv_cdf(lo + (hi-lo)*i/65536)/3 for i in range(65537)]
        np.asarray(q, "<f4").tofile(work/"quantiles.bin")
