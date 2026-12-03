"""Run asset-free numerical checks on both proposal paths."""

import itertools
import math
import random

import numpy as np

from environment import environment_tables, sample_direction
from reuse import SourceSample, bin_panel_hits, draw_panel, panel_proposal, resample


def check_environment():
    rng = random.Random(31)
    sky = np.zeros((5, 9, 3))
    sky[0, 0] = [2, 5, 1]
    sky[3, 6] = [11, 4, 81]
    for image in [sky, np.zeros((3, 1, 3)), np.full((1, 1, 3), 2.0)]:
        table, alias = environment_tables(image)
        h, w = image.shape[:2]
        angles = -np.diff(np.cos(np.linspace(0, math.pi, h+1))) * (2*math.pi/w)
        desired = (angles[:, None]*table[:, :, 3]).ravel()
        cutoff = alias[:, 0].copy().view("<f4").astype(float)
        marginal = (cutoff + np.bincount(alias[:, 1], weights=1-cutoff, minlength=h*w))/(h*w)
        np.testing.assert_allclose(marginal, desired, atol=1e-7)
        np.testing.assert_allclose(sum(desired), 1, atol=1e-7)
        for _ in range(100):
            direction, density = sample_direction(table, alias, rng)
            np.testing.assert_allclose(np.linalg.norm(direction), 1, atol=1e-14)
            assert density > 0


class LastDraw:
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


def check_light_reuse():
    # Two source surfaces propose on a shared panel grid with opposite faces.
    hits, centers = bin_panel_hits([0,0,0], [[-.5,.5,2], [.5,-.5,2], [0,0,2], [0,0,-1]],
                                  [[1,2,1], [2,3,1], [4,4,4], [1,1,1]],
                                  [0,0,2], [1,0,0], [0,-1,0], 2, .2, 1)
    np.testing.assert_array_equal(hits, [[1,2,1], [0,0,0], [0,0,0], [2,3,1]])
    normal = [0,0,1]
    first = panel_proposal(hits, centers, normal, normal, 0.1)
    second = panel_proposal(hits[::-1], centers, normal, normal, 0.1)
    receiver = panel_proposal(np.zeros_like(hits), centers, normal, normal, 0.1)
    np.testing.assert_allclose(receiver, np.full(4, .25))
    rng = random.Random(43)
    draw = draw_panel(first, rng)
    np.testing.assert_allclose(draw.weight * first[draw.sample], 1)

    # Exact expectation over both random draws and all conditional winners.
    # Each entry is the integrated RGB of a whole panel at the receiver.
    value = np.array([[3,4,8], [0,5,3], [2,7,1], [2,8,5]])
    expectation = np.zeros(3)
    for i, j in itertools.product(range(4), repeat=2):
        sources = [SourceSample(i, 1/first[i]), SourceSample(j, 1/second[j])]
        w0, w1 = receiver[i]/first[i], receiver[j]/second[j]
        for uniform, probability in [(0., w1/(w0+w1)), (1.-1e-12, w0/(w0+w1))]:
            pick = resample(sources, receiver.__getitem__, LastDraw(uniform))
            expectation += first[i]*second[j]*probability*pick.weight*value[pick.sample]
    np.testing.assert_allclose(expectation, value.sum(axis=0), rtol=1e-13)
    assert resample([], receiver.__getitem__, rng) is None


def check_background_reuse():
    # A constant RGB background integrates to itself over the unit UV square.
    # Source target magnitudes differ; each finalized initial weight must be one.
    rng = random.Random(57)
    sources = []
    for h in [1., 3., 10.]:
        candidates = (SourceSample((rng.random(), rng.random()), 1.) for _ in range(8))
        sources.append(resample(candidates, lambda uv: h, rng))
    receiver = resample(sources, lambda uv: 7., rng)
    background, core = np.array([1., 2., 4.]), np.array([3., 4., 5.])
    np.testing.assert_allclose(receiver.weight * background + core, [4., 6., 9.])


if __name__ == "__main__":
    check_environment()
    check_light_reuse()
    check_background_reuse()
    print("Passed environment alias, panel proposal, receiver normalization and background/core checks.")
