"""Shade one footprint from scratch with the same input faces in Secs. 3 and 5."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.area.rectangle import (conductor_response, rectangle_contour, refine_faces,
                                shade_faces, texel_faces)
from src.restir.reuse import lattice_offsets, panel_hits, receive


def reflections(faces, uv, view, metal):
    """Interpolate the same two triangles per texel as the boundary integrator."""
    p = np.full_like(uv, np.nan)
    # The two affine maps agree on each shared edge of this fixture.
    for corners, normals in faces:
        a, b, c = corners
        st = (uv - a) @ np.linalg.inv([b-a, c-a])
        inside = (st >= 0).all(axis=1) & (st.sum(axis=1) <= 1)
        p[inside] = normals[0] + st[inside] @ (normals[1:] - normals[0])
    if not np.isfinite(p).all():
        raise ValueError("Footprint samples outside the supplied faces")
    h = np.column_stack((p, np.sqrt(1 - (p*p).sum(axis=1))))
    rays = 2 * (h @ view)[:, None] * h - view
    return rays, np.array([conductor_response(xy, view, *metal) for xy in p])


def pixel():
    y, x = np.mgrid[-1:2, -1:2]
    normals = np.stack((.22*x + .03*y*y, .15*y - .04*x*y), axis=-1)
    faces = [face for j in range(2) for i in range(2) for face in texel_faces(normals, i, j)]
    uv, widths = np.ones(2), np.ones(2)
    metal = ([1.657, .880, .521], [9.221, 6.268, 4.836], .04)
    view = np.array([0., 0., 1.])
    center = np.array([.35, .12, 4.])
    axes = np.array([[1., 0., 0.], [0., -1., 0.]])
    radiance = np.array([1., .8, .6])

    contour = rectangle_contour(center, *axes, view)
    first = shade_faces(faces, view, contour, uv, widths, radiance, *metal)
    refined = refine_faces(faces, view, center, *axes, uv, widths, radiance, *metal)

    # Split the very same lamp into a gapless 4 x 4 grid. A displaced receiver
    # sees the same lamp at a different relative position.
    n, shift = 2048, [.317, .712]
    rng = np.random.default_rng(37)
    sums, estimates = [], []
    for k in range(4):
        samples = uv + widths * lattice_offsets(n, k, shift)
        rays, optical = reflections(faces, samples, view, metal)
        hits = panel_hits(n, rays, optical, center, axes, .25, .5, radiance)
        bins, q = hits.table()
        neighbor = panel_hits(n, rays, optical, center + [.4, 0, 0], axes, .25, .5, radiance)
        _, source = neighbor.table()
        j = receive(rng.choice(16, p=source), source, q, *rng.random(2))
        estimates.append(bins[j] / q[j])
        sums.append(bins.sum(axis=0))

    panel_mean = np.mean(sums, axis=0)
    print("Single lamp, six chords        ", first.round(6))
    print("Single lamp, refined boundary  ", refined.round(6))
    print("16 panels, four-pass table sum ", panel_mean.round(6))
    print("16 panels, four reused draws   ", np.mean(estimates, axis=0).round(6))
    # This is a numerical check on this fixture, not a general error bound.
    np.testing.assert_allclose(panel_mean, refined, rtol=.015)


if __name__ == "__main__":
    pixel()
