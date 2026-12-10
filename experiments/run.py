"""Reproduce selected area-light, solar and reservoir measurements in the paper."""
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.solar.prepare import build_solar_cells


def peaks(image):
    neighbors = np.lib.stride_tricks.sliding_window_view(image, (3, 3))
    center = image[1:-1, 1:-1]
    other = np.ones((3, 3), dtype=bool)
    other[1, 1] = False
    return (center >= 0.05) & (center > neighbors[..., other].max(axis=-1))


def camera(data):
    print("Camera orbit: crop error and matched reference peaks")
    for angle, wu, ours, ref in zip(data["yaw"], data["wu"], data["ours"], data["reference"]):
        ref = ref.astype(float)
        target = peaks(ref)
        print(f"{angle:2.0f} deg", end="")
        for name, image in (("Wu", wu), ("Ours", ours)):
            error = 100 * np.linalg.norm(image - ref) / np.linalg.norm(ref)
            matched = np.count_nonzero(peaks(image) & target)
            print(f"   {name} {error:.4f}%  {matched}/{target.sum()} peaks", end="")
        print()


def solar(patch):
    # Texels [612:617, 132:136] of the 1024 x 512 lat-long panorama.
    cells = build_solar_cells(patch)
    corners = cells["corner_rgb"].astype(float)
    upper = corners[:, :2].mean(axis=1)
    lower = corners[:, 2:].mean(axis=1)
    nodes, weights = np.polynomial.legendre.leggauss(24)
    t = (nodes + 1) / 2
    theta = (132 + cells["cell_xy"][:, 1:2] + 0.5 + t) * np.pi / 512
    domega = (2*np.pi/1024) * (np.pi/512) * np.sin(theta) * (weights/2)
    rgb = upper[:, None] + (lower - upper)[:, None] * t[None, :, None]
    flux = (rgb * domega[..., None]).sum(axis=1)
    area = domega.sum(axis=1)
    total = flux.sum(axis=0)
    # The two constant-color controls use the same FP32 palettes as the GPU.
    per_cell = (flux / area[:, None]).astype("f4")
    one_color = (total / area.sum()).astype("f4")
    np.testing.assert_allclose(area @ per_cell, total, rtol=2e-7)
    np.testing.assert_allclose(area.sum() * one_color, total, rtol=2e-7)
    print(f"Solar color ablation: {len(area)} cells, matched RGB flux {total.round(6)}")


def kettle():
    with (HERE / "kettle.csv").open(newline="") as stream:
        groups = {}
        for row in csv.DictReader(stream):
            key = (row["method"], row["wu_spp"])
            groups.setdefault(key, []).append([float(row["shading_ms"]), float(row["relative_rgb_pct"])])
    medians = {key: np.median(rows, axis=0) for key, rows in groups.items()}
    ours = medians["Ours", ""]
    near = min((v for (method, _), v in medians.items() if method == "Wu"),
               key=lambda v: abs(v[0] - ours[0]))
    quality = min((medians[k] for k, rows in groups.items()
                   if k[0] == "Wu" and all(error <= 3.4 for _, error in rows)), key=lambda v: v[0])
    print(f"Kettle near 8 ms: Wu {near[0]:.2f} ms / {near[1]:.2f}%, "
          f"Ours {ours[0]:.2f} ms / {ours[1]:.2f}%")
    print(f"Kettle at <=3.4% error: {quality[0]:.2f} / {ours[0]:.2f} ms = {quality[0]/ours[0]:.1f}x")


def visibility(maps):
    print("Fraction of unoccluded lamp luminance at 25%, 50%, 75% visible area")
    for label, tiles in zip(("(458,243), light 1", "(457,222), light 13"), maps):
        for side, ordered in (("left", tiles), ("right", tiles[:, ::-1])):
            cumulative = np.cumsum(ordered.sum(axis=0))
            shares = 100 * cumulative[[9, 19, 29]] / cumulative[-1]
            print(f"{label}  {side:5s}  " + "  ".join(f"{v:.1f}%" for v in shares))


if __name__ == "__main__":
    with np.load(HERE / "inputs.npz", allow_pickle=False) as inputs:
        camera(inputs)
        solar(inputs["solar_rgb"])
        kettle()
        visibility(inputs["lamp_tiles"])
