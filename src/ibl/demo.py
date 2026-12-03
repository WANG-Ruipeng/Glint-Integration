"""Exercise a generated material under two environments and check known integrals."""
import math

import numpy as np

if __package__:
    from .atlas import RETAINED, bake, filter_axis, footprint
    from .environment import pyramid, shade
else:
    from atlas import RETAINED, bake, filter_axis, footprint
    from environment import pyramid, shade


def demo():
    size = 32
    y, x = np.mgrid[:size, :size]*2*np.pi/size
    normals = np.stack((.2*np.sin(3*x+y), .08*np.cos(y)), axis=-1)
    panorama = np.stack((1+.95*np.sin(x), 1+.4*np.cos(y), 1+.2*np.sin(x-y)), axis=-1)
    cube = pyramid(panorama, 32)
    material = bake(normals, clusters=12)
    uv, support = (3.25, 8.75), (6, 12)
    m, q = footprint(material, uv, support)
    m_wrap, q_wrap = footprint(material, (uv[0]-size, uv[1]+size), support)
    np.testing.assert_allclose(m_wrap,m)
    np.testing.assert_allclose(q_wrap,q)
    np.testing.assert_allclose(m.sum(), RETAINED)
    first = shade(material, cube, uv, support)
    second = shade(material, [np.flip(l, axis=-1).copy() for l in cube], uv, support)
    np.testing.assert_allclose(first[::-1], second)
    assert np.ptp(first) > 1e-3

    # Flat mirror, overhead view and unit environment have analytic unit
    # transport, retaining just the truncated footprint mass.
    flat = bake(np.zeros((8, 8, 2)), clusters=16)
    white = pyramid(np.ones((8,16,3)), 8)
    np.testing.assert_allclose(shade(flat, white, (5.2,2.7), (4,3)), RETAINED)

    # Independent direct integrated Gaussian at a half-cell phase.
    signal = np.array([0.,1.,4.,0.,2.,3.,1.,0.])
    filtered = filter_axis(signal, axis=0, support=5, spacing=4)
    for j, actual in enumerate(filtered):
        expected = 0.
        for i in range(-8, 16):
            delta = (j+.5)*4-(i+.5)*2
            lo, hi = max(-5,delta-1), min(5,delta+1)
            if lo < hi:
                expected += signal[i%8]*(math.erf(hi*3/(5*math.sqrt(2)))-math.erf(lo*3/(5*math.sqrt(2))))/2
        np.testing.assert_allclose(actual, expected, atol=1e-10)
    print(f"{len(m)} parents, retained mass {m.sum():.8f}, linear RGB {first.round(6)}")
    print("Passed flat mirror, periodic UV, integrated Gaussian and environment replacement checks.")


if __name__ == "__main__":
    demo()
