"""Shade the two partial-visibility receivers with the public six-chord integrator."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.area.rectangle import rectangle_contour, shade_faces


def footprint_faces(normals, center, extent):
    low = np.floor(center - extent).astype(int)
    high = np.ceil(center + extent).astype(int)
    y, x = np.mgrid[low[1]:high[1], low[0]:high[0]]
    uv = np.stack((x, y), axis=-1)
    offsets = np.array([[[0, 0], [1, 0], [0, 1]], [[1, 1], [0, 1], [1, 0]]])
    triangles = (uv[:, :, None, None] + offsets).reshape(-1, 3, 2)
    coords = triangles % 1024
    p = normals[coords[:, :, 1], coords[:, :, 0]].copy()
    # Use the material converter's finite triangle for singular faces.
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    singular = np.abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]) < 1e-6
    base = normals[y % 1024, (x + 1) % 1024].reshape(-1, 2).repeat(2, axis=0)
    fan = np.array([[0, .00062040324], [.00053728497, -.00031020162],
                    [-.00053728497, -.00031020162]], dtype="f4")
    for half, order in enumerate(([0, 1, 2], [0, 2, 1])):
        replace = singular & (np.arange(len(p)) % 2 == half)
        p[replace] = base[replace, None] + fan[order]
    return triangles, p


def render(normals, record, lamp):
    basis = record[1:4, :3]
    uv, extent = (record[1:3, 3] % 1)*1024, record[3:5, 3]
    view = basis @ record[4, :3]
    axis_u = np.array([0., 0., 1.])
    normal = np.array([1., -1.75, 0.])
    axis_v = np.cross(normal / np.linalg.norm(normal), axis_u)
    half = float(np.float32(.04431487589522665))
    center = np.array([-1., 2., 0.]) + 2.25*half*((lamp%4-1.5)*axis_u + (lamp//4-1.5)*axis_v)
    center = basis @ (center - record[0, :3])
    u, v = half*(basis @ axis_u), half*(basis @ axis_v)
    v -= u * ((v @ u) / (u @ u))  # Remove FP32 tangent-frame roundoff.
    triangles, projected = footprint_faces(normals, uv, extent)
    lo, hi = projected.min(axis=1), projected.max(axis=1)

    def luminance(fraction, side):
        contour = rectangle_contour(center + side*(1-fraction)*u, fraction*u, v, view)
        boundary = contour[0]
        hit = ((lo <= boundary.max(axis=0)) & (hi >= boundary.min(axis=0))).all(axis=1)
        rgb = shade_faces(zip(triangles[hit], projected[hit]), view, contour, uv, extent,
                          400., [1.65700097, .88012516, .52108439], [9.2213149, 6.26778707, 4.83566175], .04)
        return rgb @ [.2126, .7152, .0722]

    full = luminance(1., 0)
    return np.array([[100*luminance(f, side)/full for f in (.25, .5, .75)] for side in (-1, 1)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("normal", type=Path, help="Wu's converted demo/scratched material (file named normal)")
    raw = parser.parse_args().normal.read_bytes()
    if sha256(raw).hexdigest() != "fe93c7d30481a7d5f46237126d7d53ccbbcbe7374547b1dcbcda6da8cc4145be":
        parser.error("Expected the pinned 1024 x 1024 scratched normal field. See the paper experiments in README.md.")
    normals = np.frombuffer(raw, "<f4").reshape(1024, 1024, 2)
    with np.load(HERE / "inputs.npz", allow_pickle=False) as data:
        for lamp, record in zip((1, 13), data["receivers"]):
            print(f"Light {lamp}: rows left/right, columns 25/50/75% visible")
            print(render(normals, record.astype(float), lamp).round(2))
