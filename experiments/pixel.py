"""Shade one footprint from scratch with the same input faces in Secs. 3 and 5."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.area.rectangle import (conductor_response, rectangle_contour, refine_faces,
                                shade_faces, texel_faces)
from src.restir.reuse import normal_disk, panel_hits, receive, shadow_samples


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

    # A displaced neighbor sees a different panel distribution.
    def sample(location, k):
        disk, radius = normal_disk(view, location, np.sqrt(2))
        bounds = [disk-radius, disk+radius]
        n, p, weight = shadow_samples(faces, uv, widths, bounds, [.317, .712], pass_index=k)
        h = np.column_stack((p, np.sqrt(1-(p*p).sum(axis=1))))
        rays = 2*(h @ view)[:, None]*h-view
        optical = np.array([conductor_response(xy, view, *metal) for xy in p])
        return panel_hits(n, rays, weight[:, None]*optical, location, axes, .25, .5, radiance)

    def lit(point):
        # A vertical strip halfway to the light blocks |x| < 0.1.
        return abs(.5*point[0]) >= .1

    rng = np.random.default_rng(37)
    sums, blocked, estimates = [], [], []
    for k in range(4):
        hits = sample(center, k)
        bins, q = hits.table()
        _, source = sample(center + [.4, 0, 0], k).table()
        j = receive(rng.choice(16, p=source), source, q, *rng.random(2))
        sums.append(bins.sum(axis=0))
        blocked.append(hits.rgb[[lit(p) for p in hits.endpoint]].sum(axis=0))
        estimates.append(hits.visible(j, lit, rng))

    panel_mean = np.mean(sums, axis=0)
    print("Single lamp, six chords       ", first.round(6))
    print("Single lamp, refined boundary ", refined.round(6))
    print("16 panels, no blocker         ", panel_mean.round(6))
    print("Strip, test every hit         ", np.mean(blocked, axis=0).round(6))
    print("Strip, reuse and four strata  ", np.mean(estimates, axis=0).round(6))
    np.testing.assert_allclose(panel_mean, refined, rtol=.015)


if __name__ == "__main__":
    pixel()
