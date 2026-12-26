"""Recompute selected measurements from the paper's archived crops and records."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.ibl.pack import layers
from src.solar.prepare import build_solar_cells


def check(values, expected, digits):
    """Compare at the precision printed in the paper."""
    np.testing.assert_allclose(values, expected, rtol=0, atol=.5 * 10**-digits)


def teaser(scenes):
    print("Fig. 1    4K metal shading (ms)    RTXDI Point    Wu (CPU)    Ours (GPU)")
    for name, probes, expected in (("shade", 2048, [183.27, 28.84, 28.72]),
                                   ("wrench", 2400, [255.97, 251.75, 253.87])):
        scene = scenes[name]
        # Point uses one Room evaluation and four lamp passes per batch.
        batches = np.asarray(scene[f"point_{probes}_ms"])
        assert batches.shape == (31, 5)
        times = [np.median(batches.sum(axis=1)), np.median(scene["wu_cpu_ms"]),
                 np.median(scene["ours_gpu_ms"])]
        check(times, expected, 2)
        print(f"{name:7}  {probes} probes per pass     {times[0]:8.2f}     {times[1]:8.2f}      {times[2]:8.2f}")
    control = np.asarray(scenes["wrench"]["point_2048_ms"])
    check(np.median(control.sum(axis=1)), 222.17, 2)


def material_storage(builds):
    # Table S1 counts the renderer buffers before alignment. Each node has
    # one byte per cluster. The other terms are headers, codebook and directions.
    nodes = sum(h * w for _, _, _, h, w in layers(512))
    atlas = nodes * 128 + 2560 + 1024 + 32768
    print("Table S1   Material MiB before alignment        CPU build (s)")
    print("   Side      Atlas   Normals    Total         Atlas   Pack normals")
    times = []
    for b, side, total in zip(builds, (1024, 4096, 8192), (36.16, 96.16, 288.16), strict=True):
        normals = side * side * 4
        np.testing.assert_array_equal([b["side"], b["atlas_bytes"], b["normal_bytes"]],
                                      [side, atlas, normals])
        sizes = np.array([atlas, normals, atlas + normals]) / 2**20
        check(sizes, [32.16, normals / 2**20, total], 2)
        steps = b["steps_s"]
        bake = sum(t for name, t in steps.items() if name != "pack_normals")
        pack = steps["pack_normals"]
        times.append([bake, pack])
        print(f"   {side:4}     {sizes[0]:6.2f}    {sizes[1]:6.2f}   {sizes[2]:6.2f}"
              f"        {bake:6.2f}         {pack:6.2f}")
    check(times, [[17.76, .12], [27.18, 2.00], [40.62, 7.67]], 2)


def allocation(rules):
    print("Table S2   Room         GPU ms   spatial (%)  temporal (%)  peak F1 (%)")
    rows = []
    for method in ("ParentsOnly", "Geometry", "PairContrast", "CenterDefect",
                   "RadianceOnly", "Mixed2k512"):
        record = rules[method]
        ms = np.median(record["batch_ms"], axis=1).mean()
        frames = np.asarray(record["frames"], dtype=float)
        assert frames.shape == (32, 7) and np.isnan(frames[0, 3])
        peaks, lost, extra = frames[:, 4:].sum(axis=0)
        hits = peaks - lost
        f1 = 100 * 2 * hits / (2 * hits + lost + extra)
        spatial, temporal = frames[:, :3].max(), frames[1:, 3].mean()
        rows.append([ms, spatial, temporal, f1])
        print(f"{method:22}  {ms:.3f}       {spatial:.3f}         {temporal:.3f}       {f1:.2f}")
    check(np.array(rows)[:, :3], [[.375, .888, 4.943], [.502, .808, 4.732],
                                 [.504, .730, 4.148], [.514, .720, 4.197],
                                 [.537, .794, 4.949], [.522, .718, 4.003]], 3)
    check(np.array(rows)[:, 3], [94.00, 94.24, 94.37, 94.42, 94.21, 94.41], 2)


def area(data):
    print("Table 1    GPU ms   missed   extra   max height error (%)")
    peaks, lost, added, height = data["square"].transpose(2, 0, 1)
    np.testing.assert_array_equal(peaks.sum(axis=1), [6638]*5)
    stats = np.column_stack((np.median(data["square_ms"], axis=1),
                             lost.sum(axis=1), added.sum(axis=1), height.max(axis=1)))
    check(stats[:, 0], [2.605, 2.637, 5.556, 7.593, 23.587], 3)
    check(stats[:, 1:3], [[58, 65], [12, 16], [0, 1], [0, 0], [0, 0]], 0)
    check(stats[:, 3], [5.17931, 2.96261, .63118, .63118, .00622], 5)
    for label, row in zip(("Raw 4", "Fixed 4", "Fixed 6", "+ ties", "+ peaks"), stats):
        print(f"{label:9}  {row[0]:6.3f}   {row[1]:6.0f}   {row[2]:5.0f}   {row[3]:.5f}")

    # A peak at the crop border has no complete neighborhood.
    images = data["orbit"].astype(float)
    windows = np.lib.stride_tricks.sliding_window_view(images, (3, 3), axis=(-2, -1))
    center = images[..., 1:-1, 1:-1]
    ring = np.ones((3, 3), dtype=bool)
    ring[1, 1] = False
    maxima = (center >= .05) & (center > windows[..., ring].max(axis=-1))
    matches = (maxima & maxima[-1]).sum(axis=(1, 2, 3))
    np.testing.assert_array_equal(matches, [270, 487, 487])
    residual = np.linalg.norm(images[:2] - images[-1], axis=(-2, -1))
    errors = 100 * residual / np.linalg.norm(images[-1], axis=(-2, -1))
    check(errors[0], [34.72, 34.24, 34.80, 35.19], 2)
    check(errors[1], [.0161, .0166, .0181, .0202], 4)
    for name, count, row in zip(("Wu", "Six chords"), matches, errors):
        print(f"Fig. 8  {name}: {count}/487 peaks, crop errors (%) {row.round(4)}")


def environment(data):
    frames = data["hdr"]
    timing = np.median(data["hdr_ms"], axis=-1).mean(axis=1)
    worst = frames[:, :, :3].max(axis=(1, 2))
    temporal = frames[:, 1:, 3].mean(axis=1)
    check(timing, [.530, .836], 3)
    check(worst, [.718, 1.216], 3)
    check(temporal, [4.003, 4.169], 3)
    for i, (section, name) in enumerate((("6.3", "Room"), ("6.1", "Kloofendal"))):
        print(f"Sec. {section}  {name}: {timing[i]:.3f} ms, spatial {worst[i]:.3f}%, temporal {temporal[i]:.3f}%")
    peaks, lost, strong, missed = frames[1, :, 4:].sum(axis=0)
    recall = 100 * (1 - np.array([lost / peaks, missed / strong]))
    check(recall, [95.61, 99.39], 2)
    print(f"Fig. 13  Kloofendal peak recall: {recall[0]:.2f}% overall, {recall[1]:.2f}% strong")


def solar(patch):
    # Table 2 uses the interpolated sky of Sec. 5. The patch starts at (612,132).
    cells = build_solar_cells(patch, interpolate=True)
    np.testing.assert_array_equal(cells["origins"], [[1, 1]])
    core = (patch - cells["background"]).astype(float)
    horizontal = .5*(core[:, :-1]+core[:, 1:])
    upper, lower = horizontal[:-1].reshape(12, 3), horizontal[1:].reshape(12, 3)
    nodes, weights = np.polynomial.legendre.leggauss(24)
    t = (nodes + 1) / 2
    theta = (132 + np.arange(12)[:, None]//4 + .5 + t) * np.pi / 512
    domega = (2*np.pi/1024) * (np.pi/512) * np.sin(theta) * (weights/2)
    rgb = upper[:, None] + (lower - upper)[:, None] * t[None, :, None]
    flux = (rgb * domega[..., None]).sum(axis=1)
    area = domega.sum(axis=1)
    total = flux.sum(axis=0)
    check(total, [6.347527, 5.999824, 5.523634], 6)
    for palette in (flux / area[:, None], np.tile(total / area.sum(), (12, 1))):
        np.testing.assert_allclose(area @ palette.astype("f4"), total, rtol=2e-7)
    print(f"Table 2 input: 12 cells, matched RGB flux {total.round(6)}")


def metrics(records):
    # Each sample stores squared RGB residual, squared reference and GPU ms.
    sse, reference, ms = np.moveaxis(records, -1, 0)
    errors = 100 * np.sqrt(sse / reference)
    return np.median(errors, axis=-1), np.median(ms, axis=-1)


def reuse(data):
    first, four = data["panels"]
    error, ms = metrics(first[0])
    check(error[0], 149.06, 2)
    check(error[1], .912, 3)
    check(ms, [5.555, .422], 3)
    print(f"Fig. 14  Kettle, first pass: {error.round(3)}% in {ms.round(3)} ms")
    error, ms = metrics(four)
    check(error[:, 0], [94.85, 153.36, 171.76, 88.20, 245.06], 2)
    check(error[:, 1], [.328, .172, .142, .026, .043], 3)
    check(ms, [[22.569, 1.682], [6.921, .455], [3.233, .165], [1.755, .309], [2.219, .233]], 3)
    print("Fig. 15a  Four passes, RTXDI Point and panel sampling")
    for i, name in enumerate(("Kettle", "Helmet", "Teapot", "Camera", "Lens detail")):
        print(f"{name:12} RGB {error[i,0]:6.2f}% / {error[i,1]:.3f}%"
              f"   GPU {ms[i,0]:6.3f} / {ms[i,1]:.3f} ms")
    speedup = np.median(four[:, 0, :, 2] / four[:, 1, :, 2])
    check(speedup, 13.42, 2)
    print(f"Median paired speedup over 30 pairs: {speedup:.2f}x")
    error, ms = metrics(data["fixed"])
    # Rows in Table S5 are means of per-setting medians.
    values = np.stack([np.r_[error[s].mean(0), ms[s].mean(0)] for s in (slice(7), slice(7, 12))])
    check(values[:, :3], [[24.91, 22.92, 22.03], [24.71, 22.95, 21.77]], 2)
    check(values[:, 3:], [[9.284, 4.432, 4.477], [28.342, 14.803, 15.045]], 3)
    for name, row in zip(("720p", "1080p"), values):
        print(f"Table S5  {name} Cells / equal / by color: {row[:3].round(2)}%, {row[3:].round(3)} ms")

    adaptive = data["adaptive"]
    groups = [adaptive[:13], adaptive[13:21], adaptive[21:], adaptive]
    means = np.stack([g.mean(0) for g in groups])
    check(means, [[16.04, 13.22, 59.59, 34.17], [17.18, 14.64, 5.32, 5.12],
                  [7.68, 7.48, 6.64, 6.85], [15.71, 13.21, 36.11, 21.69]], 2)
    print(f"Fig. 15b  4K Cells / Adaptive: {means[-1, :2].round(2)}%, {means[-1, 2:].round(2)} ms")
    for name, row, expected in (("Strip", adaptive[-1], [9.02, 8.50]),
                                ("Square", adaptive[-2], [6.34, 6.47])):
        check(row[:2], expected, 2)
        print(f"Fig. 19  {name}, full-frame RGB error: Cells {row[0]:.2f}%, Adaptive {row[1]:.2f}%")
    point_ms, cell_ms, point_error, cell_error = data["bunny"].T
    reductions = 100 * (1 - cell_error / point_error)
    check(np.median(reductions), 82.99, 2)
    print(f"Sec. 6.4  Bunny frame 16: median error reduction {np.median(reductions):.2f}%"
          f", median saving {np.median(100 * (1 - cell_ms / point_ms)):.2f}%")


if __name__ == "__main__":
    print("Replaying archived measurements. GPU timings are from the RTX 5080.")
    records = json.loads((HERE / "measurements.json").read_text(encoding="utf-8"))
    teaser(records["teaser"])
    material_storage(records["builds"])
    allocation(records["ranking"])
    with np.load(HERE / "inputs.npz", allow_pickle=False) as data:
        area(data)
        environment(data)
        solar(data["solar_rgb"])
        reuse(data)
