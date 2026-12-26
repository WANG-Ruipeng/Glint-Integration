"""Bake the paper's Wu material for the Mixed D3D12 shaders."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = "24"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
from src.ibl.atlas import PARTITIONS, SUBSETS
from src.ibl.pack import layers, nearest, pack_normals
from support import build, digest

NORMAL = "fe93c7d30481a7d5f46237126d7d53ccbbcbe7374547b1dcbcda6da8cc4145be"
TILED = "a8c0fe662ddbe30209f0384f8a8fd181a874e6733d7a6fd436ba9395243f36d1"
MATERIAL = "ad692a7eaf36c92a2a6d3a0477fd577ba6b32477459e939f8d81cdba7b3a86a6"


def partition():
    """Assign the centers of square-root warped bins to the fixed prototypes."""
    bins = np.arange(512**2)
    uv = (np.column_stack((bins % 512, bins // 512)) + .5) / 256 - 1
    prototypes = np.loadtxt(HERE.parents[1] / "src/ibl/prototypes.csv", delimiter=",")
    return nearest(np.sign(uv) * .32 * uv**2, prototypes).astype("u1")


def moments(tmp):
    stats = np.fromfile(tmp / "stats.bin", "<f8").reshape(5, 128, 6)
    np.testing.assert_array_equal(stats[:, :, 0].sum(1), 8*1024**2)
    tiles, total = stats[:4], stats[4]
    center = total[:, 1:3] / total[:, :1]
    cov = np.zeros((2, 128, 4), "<f4")
    cov[0, :, :3] = (tiles[:, :, 3:] / tiles[:, :, :1]).mean(0)
    cov[1, :, :3] = total[:, 3:] / total[:, :1] - square(center)
    return center, cov


def project(tmp, center):
    """Filter 512 x 512 spatial moments and quantize mass and centroid offsets."""
    # Include pitch 64 when computing per-cluster ranges, then keep pitches
    # 2..32 in the 19 grids addressed by the runtime shader.
    x = (np.arange(512) + .5)*2
    filters, locations, selected = [], [], []
    for pitch in (2, 4, 8, 16, 32, 64):
        y = (np.arange(1024//pitch) + .5)*pitch
        d = (x[None, :] - y[:, None] + 512) % 1024 - 512
        g = np.exp(-.5 * (d/(pitch*.7))**2)
        filters.append(g / g.sum(1, keepdims=True))
    axes = np.vstack(filters).astype("f4")
    indices = np.arange(len(axes)**2).reshape(len(axes), -1)
    offsets = np.cumsum([0] + [len(f) for f in filters])
    for j, (y0, y1) in enumerate(zip(offsets, offsets[1:])):
        for i, (x0, x1) in enumerate(zip(offsets, offsets[1:])):
            if i+j >= 3:
                cells = indices[y0:y1, x0:x1].ravel()
                locations.append(cells)
                selected.append(np.full(len(cells), max(i, j) <= 4))
    order, keep = np.concatenate(locations), np.concatenate(selected)
    field = np.memmap(tmp / "field.bin", "<f4", "r", shape=(512, 512, 128, 3))
    np.testing.assert_array_equal(field[..., 0].sum(2), 1.)
    header = np.empty((128, 5), "<f4")
    header[:, 3:] = center
    data = np.empty((keep.sum(), 128), "<u2")
    for k in range(0, 128, 8):
        block = field[:, :, k:k+8].transpose(2, 3, 0, 1).copy()
        scales = header[k:k+8]
        block[:, 1:] -= block[:, :1] * scales[:, 3:, None, None]
        z = (axes @ block) @ axes.T
        mass = z[:, 0].reshape(8, -1)[:, order].copy()
        scales[:, 0] = mass.max(1) / 255**2
        nonzero = mass >= .25 * scales[:, 0, None]
        value = np.rint(np.sqrt(np.maximum(0, mass)/scales[:, 0, None])).clip(0, 255).astype("<u2")
        for j in range(2):
            p = z[:, 1+j].reshape(8, -1)[:, order].copy() / np.maximum(mass, 1.e-22)
            p[~nonzero] = 0
            scales[:, 1+j] = np.maximum(np.abs(p).max(1)/49, 1.e-12)
            delta = np.rint(np.sign(p)*np.sqrt(abs(p)/scales[:, 1+j, None])).astype("i4")
            value |= np.clip(delta+7, 0, 14).astype("<u2") << (8+4*j)
        data[:, k:k+8] = value[:, keep].T
    data.tofile(tmp / "moments.bin")
    return header


def square(v):
    return v[..., [0, 0, 1]] * v[..., [0, 1, 1]]


def children():
    """Fit a six-child rule per parent and update its centroid transport."""
    raw = np.loadtxt(HERE / "subclusters.csv", delimiter=",", dtype="<f4").reshape(128, 8, 6)
    raw = raw.astype(float)
    x, mass, cov = raw[:, :, :2], raw[:, :, 2:3], raw[:, :, 3:]
    prob = mass / mass.sum(axis=1, keepdims=True)
    delta = x - (prob*x).sum(1, keepdims=True)
    between = (prob[..., None] * delta[..., None, :] * delta[..., None]).sum(1)
    inner = (prob*cov).sum(1)[:, [0, 1, 1, 2]].reshape(128, 2, 2)
    inv = np.linalg.inv(between + inner)
    tilt = np.zeros((128, 8), "<f4")
    tilt[:, :3] = inv.reshape(128, 4)[:, [0, 1, 3]]
    tilt[:, 3] = np.einsum("kij,kjh,kih->ki", delta, inv, delta).max(1)

    # Evaluate all 266 partitions. Reinsert within-group scatter into each
    # merged covariance so that the aggregate second moment is preserved.
    weights = SUBSETS @ mass
    scale = 1. / np.maximum(weights, 1.e-30)
    mean = (SUBSETS @ (mass*x)) * scale
    scatter = (SUBSETS @ (mass*square(x))) * scale - square(mean)
    covariance = (SUBSETS @ (mass*cov)) * scale + scatter
    loss = weights[:, :, 0] * (scatter[:, :, 0] + scatter[:, :, 2])
    best = PARTITIONS[loss[:, PARTITIONS].sum(2).argmin(1)]
    selected = np.arange(128)[:, None], best
    nodes = np.zeros((128, 6, 8), "<f4")
    nodes[:, :, :2] = mean[selected]
    nodes[:, :, 2] = weights[selected][:, :, 0]
    nodes[:, :, 4:7] = covariance[selected]
    tilt[:, 4:7] = (nodes[:, :, 2:3] * square(nodes[:, :, :2].astype(float))).sum(1)
    return tilt, nodes.transpose(1, 0, 2).copy()


def neighbors():
    cells = []
    for _, _, offset, h, w in layers(512):
        a = np.arange(offset, offset+h*w, dtype="<i4").reshape(h, w)
        shifts = ((0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, 1), (-1, 1), (1, -1))
        cells.append(np.stack([np.roll(a, shift, axis=(0, 1)).ravel() for shift in shifts], axis=1))
    return np.concatenate(cells)


def bake(source, tmp):
    normals = np.fromfile(source, "<f4").reshape(1024, 1024, 2)
    normals.tofile(tmp / "xy.bin")
    partition().tofile(tmp / "partition.bin")
    build(HERE / "field.cpp", tmp / "field.exe")
    build(HERE / "encode.cpp", tmp / "encode.exe")
    subprocess.run([tmp / "field.exe"], cwd=tmp, check=True)
    print("Filtering normal moments...", flush=True)
    center, covariance = moments(tmp)
    header = project(tmp, center)
    neighbors().tofile(tmp / "neighbors.bin")
    print("Fitting and refining spatial codes...", flush=True)
    subprocess.run([tmp / "encode.exe"], cwd=tmp, check=True)

    with (tmp / "coded.bin").open("rb") as f:
        palette = np.fromfile(f, "<u4", 256)
        codes = np.fromfile(f, "u1").reshape(263168, 4, 32)
    tilt, nodes = children()
    with (tmp / "material.bin").open("wb") as f:
        # Group the four cluster IDs per shader lane into one little-endian uint.
        header.tofile(f)
        codes.transpose(0, 2, 1).copy().tofile(f)
        palette.tofile(f)
        covariance.tofile(f)
        tilt.tofile(f)
        nodes.tofile(f)
    packed = pack_normals(normals, .32)
    packed.reshape(128, 8, 128, 8).transpose(0, 2, 1, 3).copy().tofile(tmp / "normal.bin")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path, help="Directory containing converted/normal")
    parser.add_argument("--work", required=True, type=Path, help="Directory for the two shader inputs")
    parser.add_argument("--strict", action="store_true", help="Require byte-exact Table S1 fingerprints")
    args = parser.parse_args()
    source = (args.assets / "converted/normal").resolve(strict=True)
    if digest(source) != NORMAL:
        raise ValueError(f"Unexpected Wu normal input: {source}")
    work = args.work.resolve()
    work.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=work, prefix="bake-") as scratch:
        tmp = Path(scratch)
        bake(source, tmp)
        for name, size, expected in (("normal.bin", 4194304, TILED),
                                     ("material.bin", 33721856, MATERIAL)):
            path = tmp / name
            if path.stat().st_size != size:
                raise RuntimeError(f"Unexpected size for {name}")
            actual = digest(path)
            print(f"{name}  {size:,} bytes  sha256 {actual}")
            if actual != expected:
                if args.strict or name == "normal.bin":
                    raise RuntimeError(f"Expected {expected} for {name}")
                print("Atlas differs from the paper fingerprint. Check the CPU and NumPy/BLAS "
                      "configuration before making bytewise comparisons.", file=sys.stderr)
        for name in ("normal.bin", "material.bin"):
            (tmp / name).replace(work / name)


if __name__ == "__main__":
    main()
