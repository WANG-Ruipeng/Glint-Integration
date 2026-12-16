"""Check IGFQ against an analytic mirror, a two-level signal and moment identities."""
import numpy as np

if __package__:
    from .atlas import RETAINED, bake, footprint, triangle
    from .environment import LUMA, distribute, pyramid, response, shade, winners
else:
    from atlas import RETAINED, bake, footprint, triangle
    from environment import LUMA, distribute, pyramid, response, shade, winners


def demo():
    # Squaring after resampling would erase the variance at this edge.
    stripes = np.tile(np.array([0.,2.])[None,:,None], (2,1,3))
    sample = pyramid(stripes, 1)[0][4,0,0]
    np.testing.assert_allclose(sample, [1,1,1,2])
    # Synthetic mips of luminances 0 and 2. J projects 1/32 to variance 1/8,
    # halfway between levels. V=1, Delta=8 and ||g||^2=3/4 for a half-mass mirror.
    levels = [np.zeros((6,2,2,4)), np.full((6,1,1,4), [2.,2.,2.,4.])]
    rgb, score, _ = response(levels, np.zeros(2), np.array([0.,0.,1.]),
                             [1/32,0,1/32], np.eye(3), .04, None, .5)
    np.testing.assert_allclose(rgb, .5)
    np.testing.assert_allclose(score, 4.5)
    flat = bake(np.zeros((8,8,2)))
    white = pyramid(np.ones((8,16,3)), 8)
    np.testing.assert_allclose(shade(flat, white, (5.2,2.7), (4,3), fresnel=None), RETAINED)
    for xy in ((.4,.6), (.7,.6), (1.4,.6), (1.3,.2)):
        a,b,t = np.array(list(triangle(xy))).T
        assert len(t) <= 3
        np.testing.assert_allclose([t.sum(), t@a, t@b], [1,*xy])
    # Two high scores from one group may only occupy a single refinement slot.
    scores = np.arange(128, dtype=float)
    scores[[0,33]] = (150,200)
    chosen = winners(scores)
    assert chosen[0] == 33 and 0 not in chosen and len(set((chosen%32)//2)) == 8

    size = 32
    y, x = np.mgrid[:size, :size]*2*np.pi/size
    normals = np.stack((.2*np.sin(3*x+y), .08*np.cos(y)), axis=-1)
    panorama = np.stack((1+.95*np.sin(x), 1+.4*np.cos(y), 1+.2*np.sin(x-y)), axis=-1)
    cube = pyramid(panorama, 32)
    for level in cube:
        assert np.min(level[...,3]-(level[...,:3]@LUMA)**2) >= -1e-12
    material = bake(normals)
    uv, support = (3.25, 8.75), (6, 12)
    m, q = footprint(material, uv, support)
    m_wrap, q_wrap = footprint(material, (uv[0]-size, uv[1]+size), support)
    np.testing.assert_allclose(m_wrap,m)
    np.testing.assert_allclose(q_wrap,q)
    np.testing.assert_allclose(m.sum(), RETAINED)
    for k in np.flatnonzero(m):
        f, pos = distribute(material["children"][k], material["tilt"][k],
                            material["centers"][k], q[k])
        assert f.min() >= 0
        np.testing.assert_allclose(f.sum(), 1., atol=1e-10)
        np.testing.assert_allclose(f@pos, q[k], atol=1e-10)
    coarse = shade(material, cube, uv, support, refine=False)
    refined = shade(material, cube, uv, support)
    assert np.isfinite(refined).all() and np.linalg.norm(refined-coarse) > 1e-8
    np.testing.assert_allclose(shade(material,pyramid(2*panorama,32),uv,support), 2*refined)
    print(f"IGFQ linear RGB: two taps {coarse.round(6)}, refined {refined.round(6)}")
    print("Passed second moment, mirror, scale interpolation, ranking and child conservation checks.")


if __name__ == "__main__":
    demo()
