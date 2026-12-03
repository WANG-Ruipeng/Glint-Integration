"""Extract a compact solar residual and the cells carrying its bilinear support."""
import argparse
from pathlib import Path

import numpy as np


def build_solar_cells(rgb, fraction=0.01):
    """Accept linear lat-long RGB samples. Longitude wraps at the image seam."""
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) < 2:
        raise ValueError("Expected a lat-long (height, width, 3) array")
    if not np.isfinite(rgb).all() or np.any(rgb < 0) or not 0 < fraction <= 1:
        raise ValueError("Expected finite nonnegative radiance and a fraction in (0, 1]")
    height, width = rgb.shape[:2]
    luminance = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    rows, cols = np.nonzero(luminance > fraction * luminance.max())
    background = rgb.copy()
    if rows.size:
        top, bottom = rows.min() - 1, rows.max() + 1
        if top < 0 or bottom >= height:
            raise ValueError("Core touches a pole. Select a compact interior core or use distributed IBL.")
        blend = ((rows - top) / (bottom - top))[:, None]
        ring = (1 - blend) * rgb[top, cols] + blend * rgb[bottom, cols]
        background[rows, cols] = np.minimum(rgb[rows, cols], ring)
    residual = rgb - background
    active = np.any(residual != 0, axis=2)
    # A node influences the four cells meeting at that node.
    horizontal = active | np.roll(active, -1, axis=1)
    y, x = np.nonzero(horizontal[:-1] | horizontal[1:])
    xy = np.stack((x, y), axis=1).astype(np.int32)
    right = (x + 1) % width
    corners = np.stack((residual[y, x], residual[y, right],
                        residual[y+1, x], residual[y+1, right]), axis=1)
    return dict(background=background, cell_xy=xy, corner_rgb=corners)


def self_check():
    # Six bright vertices straddle the seam. Their 4 x 3 cell support wraps.
    image = np.ones((12, 32, 3), dtype=np.float32)
    image[5:7, [31, 0, 1]] = [250, 400, 800]
    result = build_solar_cells(image)
    np.testing.assert_array_equal(result["background"], np.ones_like(image))
    assert len(result["cell_xy"]) == 12
    residual = image - result["background"]
    for (x, y), corners in zip(result["cell_xy"], result["corner_rgb"]):
        for i, (dx, dy) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
            np.testing.assert_array_equal(corners[i], residual[y+dy, (x+dx) % 32])
    dark = build_solar_cells(np.zeros_like(image))
    assert dark["corner_rgb"].shape == (0, 4, 3)
    print("Solar split passed: 6 bright vertices, 12 bilinear cells across the seam")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    bake = sub.add_parser("bake")
    bake.add_argument("image", type=Path, help="linear RGB lat-long .npy")
    bake.add_argument("output", type=Path, help="destination .npz")
    bake.add_argument("--fraction", type=float, default=0.01,
                      help="luminance threshold as a fraction of the image maximum")
    args = parser.parse_args()
    if args.command == "check":
        self_check()
        return
    result = build_solar_cells(np.load(args.image, allow_pickle=False), args.fraction)
    with args.output.open("wb") as stream:
        np.savez(stream, **result)
    print(f"Wrote {len(result['cell_xy'])} active cells to {args.output}")


if __name__ == "__main__":
    main()
