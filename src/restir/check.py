"""Small deterministic checks for the two receiver estimators in Sec. 5."""

import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from area.rectangle import conductor_response
from restir.reuse import (MASS, _boundaries, _layout, _visits, budget, lattice_offsets,
                          panel_hits, possible, receive, shadow_budget, shadow_samples,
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


def check_restriction():
    assert [shadow_budget(1., r, True) for r in (2, 7, 12)] == [512, 768, 1024]
    assert [shadow_budget(m, 7) for m in (0, .01, .125, .25, .75)] == [0, 32, 128, 192, 768]
    # Two triangles, linear projected normals, and a visible strip |z_x| <= 1.5.
    uv = np.array([[0, 0], [1, 0], [0, 1]])
    faces = [(c, (c-.5)*[.5, .25]) for c in (uv, 1-uv)]
    expected = erf(1.5/sqrt(2)) * erf(3/sqrt(2))
    for box in (None, [[.25, 0], [.75, 1]]):
        total = 0.
        for k in range(4):
            n, p, weights = shadow_samples(faces, [.5]*2, [.5]*2, [[-.125,-1], [.125,1]],
                                            [.317,.712], box=box, pass_index=k)
            assert np.max(np.abs(p[:, 0])) <= .125
            total += weights.sum()/n
        np.testing.assert_allclose(total/4, expected, atol=.002)


def check_strata():
    # Exact integration over all phase intervals, including unequal widths.
    rgb = np.eye(3)[np.arange(16)%3]
    order, contrast, distance = _layout(tuple(rgb.flat), 2.75)
    q = np.array([2, 0, 3, 5, 1, 2, 1, 1, 2, 2, 3, 0, 1, 3, 1, 5])/32
    edges = np.r_[0, np.cumsum(q[order])]
    for k, halves in [(4, 1), (1, 2), (2, 2), (3, 2), (4, 2)]:
        cuts = _boundaries(edges, contrast, k)
        # Pull every panel boundary back to the phase within its half-stratum.
        widths = np.repeat(np.diff(cuts)/halves, halves)
        starts = np.cumsum(widths)-widths
        phases = np.unique(np.clip((edges[:, None]-starts)/widths, 0, 1))
        expected = np.zeros(16)
        for left, right in zip(phases, phases[1:]):
            if right-left < 1e-12:
                continue
            for a, w in zip(starts, widths):
                u = a + w*(left+right)/2
                ids, mass = _visits(order, edges, cuts, u, distance if halves == 2 else None)
                winner = order[np.searchsorted(edges, u, side="right")-1]
                assert winner in ids and np.all(q[ids] > 0)
                np.add.at(expected, ids, mass*(right-left)*w)
        np.testing.assert_allclose(expected, q, atol=1e-12)


def check_visibility():
    # Two distinct red hits in one cell have opposite visibility. A green
    # hit on another panel is visited twice but needs only one ray.
    rays = [[.25, 1.5, 4], [.27, 1.5, 4], [-1.5, .5, 4]]
    optical = [[2, 0, 0], [2, 0, 0], [0, 4, 0]]
    hits = panel_hits(3, rays, optical, [0, 0, 4], [[1, 0, 0], [0, -1, 0]], .5, 1., [3]*3)
    rng = np.random.default_rng(17)
    for winner in (2, 4):
        calls = []

        def visible(point):
            calls.append(point[0])
            return point[0] < .26

        rgb = hits.visible(winner, visible, rng)
        np.testing.assert_allclose(rgb, [2, 4, 0])
        assert len(calls) == 3

    # At low radiance the paired rule falls back to the retained winner alone.
    hits.rgb *= .01
    bins, q = hits.table()
    for j in (2, 4):
        rgb = hits.visible(j, lambda _: True, rng, adaptive=True)
        np.testing.assert_allclose(rgb, bins[j]/q[j])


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
    check_restriction()
    check_strata()
    check_visibility()
    check_sky()
    print("Passed lattice, panel transport, stratified visibility and sky reuse checks.")
