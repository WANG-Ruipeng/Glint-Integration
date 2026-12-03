"""Build lat-long environment sampling tables for the environment-direction proposal."""

import argparse
from pathlib import Path

import numpy as np


def environment_tables(rgb):
    """Return an (H,W,4) RGB/PDF image and (H*W,2) packed alias table."""
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("Expected a non-empty linear RGB image of shape (height,width,3)")
    if not np.isfinite(rgb).all() or np.any(rgb < 0) or np.max(rgb) > np.finfo(np.float32).max:
        raise ValueError("Linear radiance must be finite, nonnegative and fit in float32")

    height, width = rgb.shape[:2]
    luminance = rgb @ [0.2126, 0.7152, 0.0722]
    # Integrate a linear tent over a texel centered on an environment sample.
    # Longitude wraps and latitude clamps to the nearest polar row.
    horizontal = (6*luminance + np.roll(luminance, 1, axis=1)
                  + np.roll(luminance, -1, axis=1)) / 8
    padded = np.pad(horizontal, ((1, 1), (0, 0)), mode="edge")
    density = (6*horizontal + padded[:-2] + padded[2:]) / 8
    edges = np.linspace(0, np.pi, height + 1)
    solid_angle = (2*np.pi / width) * (np.cos(edges[:-1]) - np.cos(edges[1:]))
    energy = np.sum(density * solid_angle[:, None])
    if energy > 0:
        density /= energy
    else:
        density.fill(1 / (4*np.pi))

    mass = (density * solid_angle[:, None]).ravel()
    count = len(mass)
    if count > np.iinfo(np.uint32).max:
        raise ValueError("The environment exceeds the 32-bit alias index range")
    scaled = count * mass
    small = list(np.flatnonzero(scaled < 1))
    large = list(np.flatnonzero(scaled >= 1))
    probability = np.ones(count, dtype="<f4")
    alias = np.arange(count, dtype="<u4")
    while small and large:
        low, high = small.pop(), large.pop()
        probability[low] = scaled[low]
        alias[low] = high
        scaled[high] -= 1 - scaled[low]
        if scaled[high] < 1:
            small.append(high)
        else:
            large.append(high)

    rows = np.empty((count, 2), dtype="<u4")
    rows[:, 0] = probability.view("<u4")
    rows[:, 1] = alias
    illumination = np.empty((height, width, 4), dtype="<f4")
    illumination[:, :, :3] = rgb
    illumination[:, :, 3] = density
    return illumination, rows


def sample_direction(illumination, rows, rng):
    """Return a direction and its PDF with respect to solid angle."""
    height, width = illumination.shape[:2]
    slot = rng.randrange(len(rows))
    cutoff = rows[slot, 0:1].view("<f4")[0]
    index = slot if rng.random() < cutoff else int(rows[slot, 1])
    y, x = divmod(index, width)
    phi = (x + rng.random()) * (2*np.pi / width)
    top, bottom = np.cos(np.array([y, y+1]) * (np.pi / height))
    cos_theta = top + rng.random() * (bottom-top)
    sin_theta = np.sqrt(max(0, 1 - cos_theta**2))
    direction = (sin_theta*np.sin(phi), cos_theta, -sin_theta*np.cos(phi))
    return direction, float(illumination[y, x, 3])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="HxWx3 linear lat-long NumPy .npy image")
    parser.add_argument("output", type=Path, help="directory for generated shader buffers")
    args = parser.parse_args()
    illumination, alias = environment_tables(np.load(args.image, allow_pickle=False))
    args.output.mkdir(parents=True, exist_ok=True)
    alias.tofile(args.output / "env-alias.bin")
    illumination.tofile(args.output / "env-pdf.bin")
    print(f"Generated environment proposal for {illumination.shape[1]} x {illumination.shape[0]} texels")
