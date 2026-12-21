"""Check the spatial stencil, byte layout and triangle flags against the shader."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.ibl.atlas import INVERSE, NODES, RETAINED, bake, footprint, stencil
from src.ibl.environment import sample_normals
from src.ibl.pack import layers


def check():
    layout = list(layers(512))
    assert len(layout)==19 and sum(h*w for _,_,_,h,w in layout)==263168
    # Compare each fixed stencil with a constrained solve from the Gaussian Gram matrix.
    gram = np.exp(-.25*((NODES[:,None]-NODES)/.7)**2)
    np.testing.assert_allclose(gram @ INVERSE,np.eye(4),atol=1e-13)
    for i,j,start,h,w in layout:
        uv = np.array([0.,1023.25])
        widths = [4.1*2**(i+.3),4.1*2**(j+.3)]
        sites,weights = stencil(512,uv,widths)
        assert np.all((sites>=start)&(sites<start+h*w))
        np.testing.assert_allclose(weights.sum(),1.)
        for width,center,size,axis in zip(widths,uv,[w,h],[0,1]):
            f = (center*size/1024-.5)%1-.5
            v = (width*size/3072)**2+.49
            rhs = .7*np.sqrt(2/v)*np.exp(-.5*(NODES-f)**2/v)
            residual = gram @ weights.reshape(4,4).sum(axis)-rhs
            np.testing.assert_allclose(residual,residual[0],atol=1e-13)

    y,x = np.mgrid[:16,:32]
    p = np.stack((.2*np.sin(np.pi*x/16),.1*np.cos(np.pi*y/8)),axis=-1)
    a = bake(p,wu=True,grid=64)
    assert a["codes"].shape==(4112,32) and a["codes"].dtype==np.uint32
    assert a["book"].nbytes==1024 and a["book"][0]&65535==0
    assert a["children"].shape==(6,128,8) and a["blend"]==.660
    uv,widths = (.5,137.),(68,93)
    sites,weights = stencil(64,uv,widths)
    k = np.arange(128)
    ids = (a["codes"][sites[:,None],k%32]>>(8*(k//32)))&255
    codes = a["book"][ids]
    m = ((codes&65535)/65535.)**2
    d = np.stack(((codes>>16)&255,codes>>24),axis=2)/127.-1
    raw = np.maximum(0,weights @ m)
    mass = raw*a["header"][:,0]
    off = np.einsum("nk,nki->ki",weights[:,None]*m,d)/np.maximum(raw[:,None],1e-20)
    expected = a["header"][:,3:]+a["header"][:,1:3]*np.clip(off,-1,1)
    got,centers = footprint(a,uv,widths)
    np.testing.assert_allclose(got,RETAINED*mass/mass.sum(),atol=1e-7)
    np.testing.assert_allclose(centers[got>0],expected[got>0],atol=2e-6)
    samples = sample_normals(a["normals"],a["scale"],np.array([[.2,.3],[.9,.8]])*[32,64])
    expected = np.array([.5*p[0,0]+.2*p[0,1]+.3*p[1,0],.7*p[1,1]+.1*p[1,0]+.2*p[0,1]])
    np.testing.assert_allclose(samples,expected,atol=.32/32766)
    print("Packed atlas passed. Verified all 19 pitch pairs, spatial codes and normal lookup.")


if __name__=="__main__":
    check()
