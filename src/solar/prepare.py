"""Split a linear latitude-longitude panorama into sky and compact solar windows."""
import argparse
from pathlib import Path

import numpy as np


def build_solar_cells(rgb, *, interpolate=False):
    """Secs. 4.2 and S2.2. Each 3 x 2 block of vertices spans 4 x 3 cells."""
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) < 4 or rgb.shape[1] < 5:
        raise ValueError("Expected linear lat-long RGB with a 5 x 4 or larger grid")
    if not np.isfinite(rgb).all() or np.any(rgb < 0):
        raise ValueError("Expected finite nonnegative radiance")
    h, w = rgb.shape[:2]
    omega = -np.diff(np.cos(np.linspace(0, np.pi, h+1)))[:, None]
    v = rgb.astype(float)
    power = (v*v).sum(axis=2)*omega
    mass = v.sum(axis=2)*omega
    total_power, total_mass = power.sum(), mass.sum()
    sky = rgb.copy()
    origins, vertices = [], []
    dominant = False
    for k in range(1 if interpolate else 3):
        # Skip both pole rows. Each candidate starts at column x, including the seam.
        rows = power[1:-2] + power[2:-1]
        scores = rows + np.roll(rows, -1, 1) + np.roll(rows, -2, 1)
        row, x = np.unravel_index(scores.argmax(), scores.shape)
        y = row + 1
        cols = (x + np.arange(3)) % w
        tile = np.ix_([y, y+1], cols)
        score = scores[row, x]
        if score <= 0 or (k == 2 and dominant):
            break
        if not interpolate and score < .015*total_power and (dominant or mass[tile].sum() < .005*total_mass):
            break
        dominant = k == 0 and score >= .9*total_power
        original = sky[tile]
        if interpolate:  # Sec. 5 holds the interpolated sky fixed for the solar comparison.
            t = np.array([1/3, 2/3], np.float32)[:, None, None]
            sky[tile] = np.minimum(original, (1-t)*rgb[y-1, cols] + t*rgb[y+2, cols])
        else:
            sky[tile] = 0
        origins.append((x, y))
        vertices.append(original - sky[tile])
        power[tile] = mass[tile] = 0
    return dict(background=sky, origins=np.array(origins, np.int32).reshape(-1, 2),
                vertices=np.array(vertices, np.float32).reshape(-1, 2, 3, 3))


def self_check():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.solar.integrate import check_integrals

    # Equal solid angles. Squared RGB selects the blue source before the green one.
    image = np.ones((20, 40, 3), np.float32)
    image[9:11, [39, 0, 1]] = [0, 0, 300]
    image[9:11, 10:13] = [0, 200, 0]
    image[1:3, 20:23] = 100
    data = build_solar_cells(image)
    np.testing.assert_array_equal(data["origins"], [[39, 9], [10, 9], [20, 1]])
    restored = data["background"].copy()
    for (x, y), block in zip(data["origins"], data["vertices"]):
        restored[y:y+2, (x+np.arange(3)) % 40] += block
    np.testing.assert_array_equal(restored, image)
    image[9:11, 10:13] *= 100
    assert len(build_solar_cells(image)["origins"]) == 1
    assert len(build_solar_cells(np.ones((64, 128, 3)))["origins"]) == 0
    sky = build_solar_cells(image, interpolate=True)["background"]
    np.testing.assert_allclose(sky[9, 10], [0, 1, 0])
    check_integrals()
    print("Solar windows, longitude wrap, sky reconstruction and tent moments passed")


if __name__ == "__main__":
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
    else:
        cells = build_solar_cells(np.load(args.image, allow_pickle=False), interpolate=args.interpolate)
        with args.output.open("wb") as stream:
            np.savez(stream, **cells)
        print(f"Wrote {len(cells['origins'])} solar windows to {args.output}")
