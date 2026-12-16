"""Split a linear panorama at six vertices and export its 12 bilinear cells."""
import argparse
from pathlib import Path

import numpy as np


def build_solar_cells(rgb, *, interpolate=False):
    """Sec. 4.2 maximizes integrated squared luminance. Sec. 5 interpolates sky."""
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.shape[0] < 4 or rgb.shape[1] < 5:
        raise ValueError("Expected linear lat-long RGB with a 5 x 4 or larger grid")
    if not np.isfinite(rgb).all() or np.any(rgb < 0):
        raise ValueError("Expected finite nonnegative radiance")
    height = rgb.shape[0]
    y = rgb @ np.array([.2126, .7152, .0722])
    omega = -np.diff(np.cos(np.linspace(0, np.pi, height+1)))
    energy = (y*y) * omega[:, None]
    # Leave a border of one vertex on each side for bilinear interpolation.
    windows = np.lib.stride_tricks.sliding_window_view(energy[1:-1, 1:-1], (2, 3))
    scores = windows.sum(axis=(-1, -2))
    top, left = np.unravel_index(scores.argmax(), scores.shape)
    tile = np.s_[top:top+4, left:left+5]
    background = rgb.copy()
    patch = background[tile]
    if interpolate:
        for j in (1, 2):
            sky = (1-j/3)*patch[0, 1:4] + (j/3)*patch[3, 1:4]
            patch[j, 1:4] = np.minimum(patch[j, 1:4], sky)
    else:
        patch[1:3, 1:4] = 0
    core = rgb[tile] - patch
    j, i = np.indices((3, 4)).reshape(2, -1)
    xy = np.column_stack((left+i, top+j)).astype(np.int32)
    corners = np.stack((core[j, i], core[j, i+1], core[j+1, i], core[j+1, i+1]), axis=1)
    return dict(background=background, cell_xy=xy, corner_rgb=corners)


def self_check():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.solar.integrate import check_integrals, solar_chart

    # The equatorial spot outweighs the brighter polar one in solid angle.
    image = np.ones((20, 40, 3), dtype=np.float32)
    image[1:3, 20:23] = 420
    image[9:11, 10:13] = [250, 400, 800]
    for interpolate in (False, True):
        data = build_solar_cells(image, interpolate=interpolate)
        np.testing.assert_array_equal(data["cell_xy"][0], (9, 8))
        mid, basis = solar_chart(data, (0, 0, 1))
        assert np.linalg.norm(mid) < 1 and abs(np.linalg.det(basis)) > 1e-8
        sky = data["background"]
        np.testing.assert_array_equal(sky[9:11, 10:13], float(interpolate))
        assert data["corner_rgb"].shape == (12, 4, 3)
        for (x, y), corners in zip(data["cell_xy"], data["corner_rgb"]):
            np.testing.assert_array_equal(sky[y:y+2, x:x+2] + corners.reshape(2, 2, 3),
                                          image[y:y+2, x:x+2])
    image[9, 10] = [0, 2, .5]
    np.testing.assert_array_equal(build_solar_cells(image, interpolate=True)["background"][9, 10],
                                  [0, 1, .5])
    check_integrals()
    print("Solar split, 12 bilinear cells, affine chart and overlap quadrature passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    bake = sub.add_parser("bake")
    bake.add_argument("image", type=Path, help="linear RGB lat-long .npy")
    bake.add_argument("output", type=Path, help="destination .npz")
    bake.add_argument("--interpolate", action="store_true", help="Sec. 5 sky interpolation")
    args = parser.parse_args()
    if args.command == "check":
        self_check()
        return
    result = build_solar_cells(np.load(args.image, allow_pickle=False), interpolate=args.interpolate)
    with args.output.open("wb") as stream:
        np.savez(stream, **result)
    print(f"Wrote 12 cells from {result['cell_xy'][0]} to {args.output}")


if __name__ == "__main__":
    main()
