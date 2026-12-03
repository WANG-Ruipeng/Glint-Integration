"""Per-pixel light proposals and one generation of receiver-side reservoir reuse."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


def bin_panel_hits(surface, world_rays, ray_rgb, center, axis_u, axis_v,
                   grid_size, half_size, pitch):
    """Bin front-facing footprint rays on a coplanar grid of square emitters.

    axis_u x axis_v points towards the receiving surface; center is the center
    of the entire grid. Rays may carry material-dependent RGB throughputs.
    Returns row-major RGB bins and the surface-to-center vectors for the guide.
    """
    rays = np.asarray(world_rays, dtype=float)
    weights = np.asarray(ray_rgb, dtype=float)
    if not isinstance(grid_size, int) or grid_size < 1 or not (0 < 2*half_size <= pitch):
        raise ValueError("Expected positive dimensions and non-overlapping panels")
    if rays.ndim != 2 or rays.shape[1] != 3 or rays.shape != weights.shape:
        raise ValueError("Expected Nx3 ray directions and matching RGB weights")
    if not np.isfinite(rays).all() or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Ray directions and nonnegative weights must be finite")
    u, v = np.array([axis_u, axis_v], dtype=float)
    if not np.allclose([np.dot(u,u), np.dot(v,v), np.dot(u,v)], [1, 1, 0]):
        raise ValueError("Expected orthonormal panel axes")
    delta = np.asarray(center, dtype=float) - np.asarray(surface, dtype=float)
    normal = np.cross(u, v)
    denominator = rays @ normal
    distance = np.divide(delta @ normal, denominator, out=np.zeros(len(rays)), where=denominator < -1e-7)
    hit = rays * distance[:, None] - delta
    midpoint = 0.5 * (grid_size-1)
    coordinates = np.column_stack((hit @ u, hit @ v)) / pitch + midpoint
    ij = np.floor(coordinates + 0.5).astype(int)
    valid = ((distance > 0) & np.all((ij >= 0) & (ij < grid_size), axis=1)
             & np.all(np.abs(coordinates - ij) <= half_size/pitch, axis=1))
    bins = np.zeros((grid_size**2, 3))
    np.add.at(bins, ij[valid,1]*grid_size + ij[valid,0], weights[valid])
    y, x = np.indices((grid_size, grid_size))
    centers = delta + pitch*((x.ravel()-midpoint)[:, None]*u + (y.ravel()-midpoint)[:, None]*v)
    return bins, centers


def panel_proposal(pilot_rgb, surface_to_lights, normal, view, fallback_fraction):
    """Build per-light probabilities from footprint pilot bins and light geometry.

    pilot_rgb[j] is the summed linear RGB contribution of pilot rays hitting
    panel j. A common scale (including the pilot sample count) cancels.
    Supply world-space surface-to-light-center vectors and unit normal/view.
    """
    pilot = np.asarray(pilot_rgb, dtype=float)
    delta = np.asarray(surface_to_lights, dtype=float)
    normal, view = np.asarray(normal, dtype=float), np.asarray(view, dtype=float)
    if pilot.ndim != 2 or pilot.shape[1] != 3 or not len(pilot) or delta.shape != pilot.shape:
        raise ValueError("Supply one RGB pilot bin and one direction vector per panel")
    if not 0 < fallback_fraction <= 1 or not np.isfinite(pilot).all() or (pilot < 0).any():
        raise ValueError("Expected nonnegative finite pilot RGB and a fallback fraction in (0,1]")
    for vector in (normal, view):
        if vector.shape != (3,) or not np.isclose(np.linalg.norm(vector), 1):
            raise ValueError("Expected unit normal and view direction")
    squared_distance = np.sum(delta * delta, axis=1)
    if not np.isfinite(squared_distance).all() or (squared_distance <= 0).any():
        raise ValueError("Light centers must be finite and distinct from the surface")

    light = delta / np.sqrt(squared_distance[:, None])
    half = light + view
    lengths = np.linalg.norm(half, axis=1)
    half = np.divide(half, lengths[:, None], out=np.zeros_like(half), where=lengths[:, None] > 0)
    half_cosine = np.clip(half @ normal, 0, 1)
    lobe = 0.02 + np.exp(-0.5 * (1 - half_cosine**2) / 0.14**2)
    geometric = lobe * (0.02 + np.clip(light @ normal, 0, 1)) / squared_distance
    geometric /= geometric.sum()
    luminance = pilot @ [0.2126, 0.7152, 0.0722]
    if luminance.sum() == 0:
        return geometric
    return (1 - fallback_fraction) * luminance / luminance.sum() + fallback_fraction * geometric


@dataclass(frozen=True)
class SourceSample:
    """Payload and multiplicative weight exported by a fresh source."""

    sample: object
    weight: float


def draw_panel(probabilities, rng):
    """Draw a raw light ID and attach its source reciprocal probability."""
    probabilities = np.asarray(probabilities, dtype=float)
    if (probabilities.ndim != 1 or not len(probabilities) or np.any(probabilities <= 0)
            or not np.isclose(probabilities.sum(), 1.0, rtol=1e-12, atol=1e-12)):
        raise ValueError("Panel proposals must be normalized and have full support")
    panel = rng.choices(range(len(probabilities)), weights=probabilities, k=1)[0]
    return SourceSample(panel, 1.0 / probabilities[panel])


def resample(sources, target, rng):
    """Retarget fresh source samples, returning the winner and its final weight.

    For a raw candidate supply 1/q as source weight. For an initial reservoir
    supply its finalized weight. Filter incompatible source pixels in the caller.
    target(sample) must be strictly positive everywhere the contribution can
    have support. These routines require positive targets (use a small floor).
    """
    total, count, chosen, chosen_target = 0.0, 0, None, 0.0
    for source in sources:
        h = float(target(source.sample))
        weight = h * source.weight
        if not (isfinite(h) and h > 0 and isfinite(weight) and weight > 0):
            raise ValueError("Reservoir targets and source weights must be finite and positive")
        total += weight
        count += 1
        if rng.random() * total < weight:
            chosen, chosen_target = source.sample, h
    if count == 0:
        return None
    return SourceSample(chosen, total / (count * chosen_target))
