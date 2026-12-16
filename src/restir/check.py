"""Small deterministic checks for the two receiver estimators in Sec. 5."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from area.rectangle import conductor_response
from restir.reuse import (MASS, budget, lattice_offsets, panel_hits, possible, receive,
                          sky_offsets, sky_sample, sky_uv, sky_with_sun)


def check_footprint():
    assert [budget(a) for a in (0, 1, 67, 336)] == [0, 32768, 16384, 2048]
    view = np.array([0., 0., 1.])
    center = 4 * view
    assert possible(view, center, 1., [[-.1, -.1, .1, .1]])
    assert not possible(view, center, 1., [[.5, .4, .6, .6]])
    n, shift = budget(336), (.317, .712)
    offsets = np.vstack([lattice_offsets(n, r, shift) for r in range(4)])
    assert len(np.unique(offsets, axis=0)) == len(offsets)
    assert .99 < len(offsets) / (4*n) < 1

    # A linear projected-normal field on the footprint. Use the same optics
    # as Sec. 3.1, then trace one pass into the coplanar array.
    p = .22 * lattice_offsets(n, 0, shift)
    h = np.column_stack((p, np.sqrt(1 - (p*p).sum(axis=1))))
    rays = 2 * (h @ view)[:, None] * h - view
    optical = [conductor_response(xy, view, [1.4, .9, .6], [4., 3., 2.], .04) for xy in p]
    axes = [[1, 0, 0], [0, -1, 0]]
    hits = panel_hits(n, rays, optical, center, axes, .5, 1., [400]*3)
    bins, q = hits.table()
    assert len(hits.panel) == len(rays)
    np.testing.assert_allclose(bins.sum(axis=0), np.rint(np.array(optical)*16384).sum(axis=0)
                               * 400 / (n*16384))
    np.testing.assert_allclose(q.sum(), 1.)
    np.testing.assert_allclose(q, np.linalg.norm(bins, axis=1) / np.linalg.norm(bins, axis=1).sum())

    # A gap at the array center produces no endpoints.
    empty = panel_hits(1, [view], [[1]*3], center, axes, .4, 1., [1]*3)
    np.testing.assert_array_equal(empty.table()[1], np.full(16, 1/16))
    np.testing.assert_array_equal(empty.visible(0, None, None), np.zeros(3))


def check_coupling():
    # Enumerate all branches including zero support, two deficits and rejection.
    p = np.array([.5, 0, .25, .25])
    q = np.array([.25, .125, .625, 0])
    joint = np.zeros((4, 4))
    for j in np.flatnonzero(p):
        for a in (.25, .75):
            for b in (.125, .375, .625, .875):
                joint[j, receive(j, p, q, a, b)] += p[j] / 8
    np.testing.assert_allclose(joint.sum(axis=0), q)
    np.testing.assert_allclose(joint.diagonal(), np.minimum(p, q))


def check_visibility():
    # Two red endpoints of unequal weight and a green endpoint. Only the
    # smaller red one and the green one see their lights.
    rays = [[.25, 1.5, 4], [.75, 1.5, 4], [-1.5, .5, 4]]
    optical = [[1, 0, 0], [3, 0, 0], [0, 4, 0]]
    hits = panel_hits(3, rays, optical, [0, 0, 4], [[1, 0, 0], [0, -1, 0]], .5, 1., [3]*3)
    bins, q = hits.table()
    np.testing.assert_array_equal(hits.panel, [2, 2, 4])
    np.testing.assert_array_equal(q[[2, 4]], [.5, .5])
    rng = np.random.default_rng(17)
    for winner in (2, 4):
        calls = []

        def visible(point):
            calls.append(point[0])
            return point[0] < .5

        # Eight strata exactly cover these cell intervals. Repeated visits
        # to a cell require only one test, irrespective of the starting panel.
        rgb = hits.visible(winner, visible, rng, visits=8, grid=4)
        np.testing.assert_allclose(rgb, [1, 4, 0])
        assert len(calls) == 3
        np.testing.assert_allclose(hits.visible(winner, lambda _: True, rng), bins[winner]/q[winner])


def check_sky():
    samples = sky_uv((0x12345678, 0xabcdef12))
    for axis in samples.T:
        np.testing.assert_array_equal(np.sort((axis * 256).astype(int)), np.arange(256))
    np.testing.assert_allclose(sky_offsets(np.array([0., .5, 1.])), [-1, 0, 1], atol=1e-13)
    np.testing.assert_allclose(MASS**2, .994607696772)
    sky = np.ones((256, 3)) * MASS**2
    imports = [sky_sample(samples, sky, u) for u in (.1, .3, .5, .7, .9)]
    np.testing.assert_allclose(sky_with_sun(sky, imports, lambda _: sky[0], [1, 2, 3]),
                               sky[0] + [1, 2, 3])

    # Enumerate all potential imports. The source and receiver shade the same
    # UV differently, and the black source sample needs the positive floor.
    uv = np.array([[.1, .2], [.2, .4], [.7, .8]])
    source = np.array([[0]*3, [.1]*3, [.5]*3])
    prob = np.array([1., 10., 50.]) / 61
    local = np.tile([1., 4., 1.], (256, 1))
    sun = np.array([7., 5., 6.])

    def evaluate(st):
        return np.array([st[1], 2., st[0]])

    estimate = np.zeros(3)
    for u, p in zip(np.cumsum(prob) - .5*prob, prob):
        imported = sky_sample(uv, source, u)
        estimate += p * sky_with_sun(local, [imported], evaluate, sun)
    expected = (local.sum(axis=0) + np.mean([evaluate(s) for s in uv], axis=0)) / 257
    np.testing.assert_allclose(estimate, expected + sun)


if __name__ == "__main__":
    check_footprint()
    check_coupling()
    check_visibility()
    check_sky()
    print("Passed lattice, panel transport, stratified visibility and sky reuse checks.")
