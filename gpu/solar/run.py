"""Render Fig. 18 on Bunny with matched sky reuse and two solar estimators."""
import argparse
import csv
import json
import lzma
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "ibl"), str(HERE.parents[1])]
from assets import prepare as prepare_assets
import bunny
import camera
from support import build, digest, dxc, preview
from src.solar.prepare import build_solar_cells

CROPS = {"A": (405, 313), "B": (360, 418)}
METHODS = ("point32", "cells")


def compile_renderer(tmp):
    shaders = [(1, "cells.hlsl", "CS", []),
               (2, "reservoir.hlsl", "init", ["-DPOINT=1"]),
               (3, "reservoir.hlsl", "init", []),
               (4, "reservoir.hlsl", "combine", []),
               (5, "reservoir.hlsl", "rawReference", ["-DREFERENCE=1"])]
    for index, name, entry, flags in shaders:
        subprocess.run([dxc(), "-O3", "-T", "cs_6_6", "-E", entry, *flags, HERE/name,
                        "-Fo", tmp/f"{index}.dxil"], check=True)
    build(HERE/"render.cpp", tmp/"render.exe", libs=("d3d12.lib", "dxgi.lib", "d3dcompiler.lib"))


def luma(rgb):
    return rgb[..., 0]*.2126 + rgb[..., 1]*.7152 + rgb[..., 2]*.0722


def direction(x, y):
    phi, theta = x*(2*np.pi/1024), y*(np.pi/512)
    return np.stack((np.sin(theta)*np.sin(phi), np.cos(theta), -np.sin(theta)*np.cos(phi)), axis=-1)


def prepare(tmp, assets, frame):
    expected = json.loads((HERE/"expected.json").read_text(encoding="utf8"))
    for name in ("normal", "bound2", "bunny.tar.gz"):
        src = assets/name if name.endswith(".gz") else assets/"converted"/name
        if digest(src) != expected[name]:
            raise ValueError(f"Unexpected input {src}")

    scene, _ = camera.configuration(assets/"wu/demo")
    scene["rect_half"] *= 2
    model, _ = bunny.mesh(assets)
    gb, _ = camera.render(800, frame, model, scene)
    gb = gb.reshape(800, 800, 5, 4)
    gb.tofile(tmp/"frame.bin")
    for name, (x, y) in CROPS.items():
        gb[y:y+64, x:x+64].tofile(tmp/(name+".bin"))

    normal = statistics.NormalDist()
    lo, hi = normal.cdf(-3), normal.cdf(3)
    lut = [normal.inv_cdf(lo+(hi-lo)*i/65536)/3 for i in range(65537)]
    np.array(lut, "<f4").tofile(tmp/"quantiles.bin")
    data = lzma.decompress((HERE/"kloofendal.rgb.xz").read_bytes())
    (tmp/"kloofendal.rgb").write_bytes(data)
    if digest(tmp/"kloofendal.rgb") != expected["kloofendal.rgb"]:
        raise ValueError("Unexpected Kloofendal HDR input")
    hdr = np.frombuffer(data, "<f4", offset=8).reshape(512, 1024, 3)
    full = np.zeros((512, 1024, 4), "<f4")
    full[..., :3] = hdr
    full.tofile(tmp/"full.bin")

    # Remove the six bright vertices and replace them by the interpolated sky.
    split = build_solar_cells(hdr, interpolate=True)
    x0, y0 = split["origins"][0] - 1
    # The experiment interpolates in FP64 and stores each result as FP32.
    sky = hdr.copy()
    for row in (y0+1, y0+2):
        weight = np.float64(row-y0)/3
        cols = slice(x0+1, x0+4)
        interp = (1-weight)*hdr[y0, cols] + weight*hdr[y0+3, cols]
        sky[row, cols] = np.minimum(hdr[row, cols], interp)
    with (tmp/"background.rgb").open("wb") as f:
        f.write(data[:8])
        sky.tofile(f)
    xs, ys = np.meshgrid(x0+np.arange(5)+.5, y0+np.arange(4)+.5)
    angle = np.deg2rad(150)
    co, si = np.cos(angle), np.sin(angle)
    rotation = np.array([[co, 0, si], [0, 1, 0], [-si, 0, co]])
    chart = np.zeros((43, 4), "<f4")
    chart[:20, :3] = direction(xs, ys).reshape(-1, 3) @ rotation.T
    chart[20:40, :3] = (hdr-sky)[y0:y0+4, x0:x0+5].reshape(-1, 3)
    chart[40, :3] = rotation @ direction(xs.mean(), ys.mean())
    chart[40, 3] = (2*(2*np.pi/1024)+1.5*(np.pi/512))+1.e-5
    bounds = np.memmap(assets/"converted/bound2", "<f4", "r", offset=4, shape=(1024*1024, 4))
    chart[41] = [*bounds[:, :2].min(0), *bounds[:, 2:].max(0)]
    chart[42] = [x0+.5, y0+.5, luma(chart[20:40, :3]).sum(), 0]
    chart.tofile(tmp/"chart.bin")
    return expected, gb[:, :, 0, 3] == 1


def image(path, side):
    rgb = np.fromfile(path, "<f4").reshape(side, side, 4)[..., :3]
    if not np.isfinite(rgb).all():
        raise RuntimeError(f"Nonfinite image in {path}")
    return rgb.astype(float)


def render(args, tmp):
    assets, out = args.assets.resolve(), args.work.resolve()
    expected, foreground = prepare(tmp, assets, args.frame)
    compile_renderer(tmp)
    subprocess.run([tmp/"render.exe", tmp, assets, str(int(args.reference))], cwd=tmp, check=True)
    files = ["frame.bin", "chart.bin", "background.rgb", "quantiles.bin",
             "A.bin", "B.bin", "point32.bin", "cells.bin"]
    if args.reference:
        files += [f"{win}{half}.bin" for win in CROPS for half in range(2)]
    hashes = {name: digest(tmp/name) for name in files}
    mismatches = [name for name in files if hashes[name] != expected[name]]
    with (tmp/"times.csv").open() as f:
        measured = [row for row in csv.DictReader(f) if int(row["batch"]) >= 0]
    shutil.copyfile(tmp/"times.csv", out/"times.csv")
    results = dict(frame=args.frame, seed=215227, passes=4, sha256=hashes, mismatches=mismatches,
                   gpu_ms={}, reference=args.reference)
    images = {m: image(tmp/(m+".bin"), 800) for m in METHODS}
    exposure = .75 / np.percentile(luma(images["cells"])[foreground], 85)
    for method, rgb in images.items():
        times = [float(r["total_ms"]) for r in measured if r["method"] == method]
        if len(times) != 5 or not all(v > 0 for v in times):
            raise RuntimeError("Incomplete GPU timings")
        ms = statistics.median(times)
        results["gpu_ms"][method] = ms
        print(f"{method}: median {ms:.3f} ms for four full-frame shading passes")
        preview(out/(method+".png"), rgb, exposure)
        if args.keep_linear:
            shutil.copyfile(tmp/(method+".bin"), out/(method+".bin"))
    for win, (x, y) in CROPS.items():
        crops = {m: rgb[y:y+64, x:x+64] for m, rgb in images.items()}
        if win == "B" and not np.array_equal(crops["point32"], crops["cells"]):
            raise RuntimeError("The sky-only control differs between methods")
        if args.reference:
            ref = .5*(image(tmp/(win+"0.bin"), 64) + image(tmp/(win+"1.bin"), 64))
            errors = {m: float(100*np.linalg.norm(c-ref)/np.linalg.norm(ref)) for m, c in crops.items()}
            results.setdefault("rgb_error_percent", {})[win] = errors
            print(f"Crop {win}: Point {errors['point32']:.3f}%, Cells {errors['cells']:.3f}%")
            preview(out/("reference-"+win+".png"), ref, exposure)
    (out/"results.json").write_text(json.dumps(results, indent=2)+"\n", encoding="utf8")
    if mismatches:
        message = "Different fingerprints: " + ", ".join(mismatches)
        if args.strict:
            raise RuntimeError(message)
        print(message, file=sys.stderr)
    else:
        print("Matched the archived frame, light, sampling tables and rendered images.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--fetch", action="store_true", help="Download missing pinned assets")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--frame", type=int, choices=[23], default=23)
    parser.add_argument("--reference", action="store_true", help="Integrate the two 64 x 64 UV references")
    parser.add_argument("--strict", action="store_true", help="Require byte-exact archive fingerprints")
    parser.add_argument("--keep-linear", action="store_true", help="Keep both linear 800 x 800 RGBA32F buffers")
    args = parser.parse_args()
    prepare_assets(args.assets.resolve(), ["solar"], fetch=args.fetch)
    args.work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.work) as scratch:
        render(args, Path(scratch).resolve())


if __name__ == "__main__":
    main()
