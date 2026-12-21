"""Check mixed footprint quadrature, RGB contrast and angular moments."""
import numpy as np

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.ibl.atlas import (PARTITIONS, RETAINED, bake, footprint, merge,
                           split_children, square)
from src.ibl.environment import distribute, pyramid, response, shade, shade_sky, winners


def demo():
    # Variance 1 on the major axis places taps one texel to each side.
    # Only the midpoint sees red. It changes the score but contributes no radiance.
    cube = np.zeros((6,8,8,3))
    cube[4,:,3:5,0] = 1
    levels = [cube,np.zeros((6,4,4,3))]
    args = (levels,np.zeros(2),np.array([0.,0.,1.]),[1/64,0,0],np.eye(3),0,None,.5)
    rgb,score,_ = response(*args)
    np.testing.assert_allclose(rgb,[.25,0,0])
    np.testing.assert_allclose(score,.75)
    cube[4,:,3:5,0] = 0
    cube[4,:,2,0] = cube[4,:,5,2] = 1
    rgb,score,_ = response(*args)
    np.testing.assert_allclose(rgb,[.125,0,.125])
    np.testing.assert_allclose(score,.75)
    selected = winners(np.arange(128,dtype=float))
    np.testing.assert_array_equal(selected,np.arange(96,128))

    assert PARTITIONS.shape==(266,6)
    before = split_children(np.random.default_rng(7).normal(size=(80,2)))
    after,tilt = merge(before)
    def second(nodes):
        return nodes[:,0] @ (nodes[:,3:]+square(nodes[:,1:3]))
    np.testing.assert_allclose(second(after),second(before))
    for q in (np.array([.01,.02]),np.array([8.,-3.])):
        prob,x = distribute(after,tilt,np.zeros(2),q)
        assert prob.min()>=0
        np.testing.assert_allclose(prob.sum(),1.)
        np.testing.assert_allclose(prob @ x,q)

    # Blend weight 0, 1/2, 1. Count callback visits to catch extra branch work.
    for widths,w in (((1,250),0),((4,20),.5),((16,8),1)):
        calls = []
        def direct(uv):
            calls.append("direct")
            assert uv.shape==(2048,2) and (abs(uv)<widths).all()
            np.testing.assert_allclose(uv.mean(0),0,atol=1e-12)
            return np.ones((len(uv),3))
        def atlas():
            calls.append("atlas")
            return 3*RETAINED*np.ones(3)
        rgb = shade_sky([0,0],widths,atlas,direct)
        np.testing.assert_allclose(rgb,RETAINED*(1+2*w))
        assert len(calls)==1+(0<w<1)

    # The small grid exercises all 19 layers while keeping the test lightweight.
    white = pyramid(np.ones((8,16,3)),8)
    flat = bake(np.zeros((8,8,2)),grid=64)
    for widths in ((1,256),(8,16)):
        np.testing.assert_allclose(shade(flat,white,(0,0),widths,fresnel=None),RETAINED)
    y,x = np.mgrid[:32,:32]*np.pi/16
    material = bake(np.stack((.2*np.sin(3*x+y),.08*np.cos(y)),axis=-1),grid=64)
    env = np.stack((1+.95*np.sin(x),1+.4*np.cos(y),1+.2*np.sin(x-y)),axis=-1)
    uv,widths = (201,303),(64,96)
    m,q = footprint(material,uv,widths)
    m2,q2 = footprint(material,(uv[0]+1024,uv[1]-1024),widths)
    np.testing.assert_allclose(m.sum(),RETAINED)
    np.testing.assert_allclose(m2,m)
    np.testing.assert_allclose(q2,q)
    rgb = shade(material,pyramid(env,32),uv,widths)
    np.testing.assert_allclose(shade(material,pyramid(2*env,32),uv,widths),2*rgb)
    assert np.all(rgb>0)
    print(f"Mixed quadrature passed. Linear RGB {rgb.round(6)}")


if __name__=="__main__":
    demo()
