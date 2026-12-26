"""Teapot comparison in Figs. 15(a) and 16. Use the GPU package asset setup first."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

from geometry import SIDE, geometry

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from assets import LIB, prepare
from support import build, digest, dxc, preview

SEEDS = (218351, 485773, 807319, 1000003, 1000033, 1000037)
SCALE = 55 / 400
SHADERS = [
    ("../area/reference.hlsl", "main"),
    ("point_guide.hlsl", "pilot"),
    ("resample.hlsl", "standardInitial"),
    ("resample.hlsl", "standardTemporal"),
    ("resample.hlsl", "standardSpatial"),
    ("resample.hlsl", "standardShade"),
    ("queue.hlsl", "fpReset"),
    ("queue.hlsl", "fpActive"),
    ("queue.hlsl", "fpArguments"),
    ("panel_guide.hlsl", "footprintPilot"),
    ("resample.hlsl", "standardTemporal"),
    ("resample.hlsl", "standardSpatial"),
]


def compile_renderer(assets, scratch):
    headers = scratch / LIB.removesuffix(".zip") / "Include"
    with zipfile.ZipFile(assets / LIB) as archive:
        for name in archive.namelist():
            if name.startswith(headers.relative_to(scratch).as_posix() + "/"):
                archive.extract(name, scratch)
    compiler = dxc()
    for slot, (name, entry) in enumerate(SHADERS):
        subprocess.run([compiler, "-T", "cs_6_6", "-E", entry, "-O3", "-I", headers,
                        "-DPANEL_REFERENCE=1", f"-DPANEL={int(slot >= 10)}",
                        HERE / name, "-Fo", scratch / f"{slot}.dxil"], check=True)
    exe = scratch / "render.exe"
    build(HERE / "render.cpp", exe, ["/I" + str(headers)], ["d3d12.lib", "dxgi.lib"])
    return exe


def read_image(path):
    rgba = np.fromfile(path, dtype="<f4").reshape(SIDE, SIDE, 4)
    if not np.isfinite(rgba).all():
        raise ValueError(f"Nonfinite pixel in {path.name}")
    return rgba


def score(mask, scratch, out, seeds, passes, expected):
    results = {"metal_pixels": int(mask.sum()), "passes": passes, "seeds": list(seeds)}
    mismatches = []
    for name in ("gbuffer.bin", "camera.bin", "reference.rgba"):
        if digest(scratch / name) != expected[name]:
            mismatches.append(name)

    reference = read_image(scratch / "reference.rgba")[..., :3] * SCALE
    norm = np.linalg.norm(reference[mask].astype(float))
    if norm == 0:
        raise ValueError("No reference energy on the teapot")
    times = out / "times.csv"
    shutil.copyfile(scratch / "times.csv", times)
    with times.open() as f:
        stamps = {(r["method"], int(r["seed"]), int(r["batch"]), int(r["pass"])): float(r["gpu_ms"])
                  for r in csv.DictReader(f) if int(r["batch"]) >= 0}

    images = {}
    for method in ("point", "panel"):
        errors, durations = [], []
        for seed in seeds:
            estimate = np.zeros_like(reference, dtype=float)
            for i in range(passes):
                name = f"{seed}-{method}-{i}.rgba"
                rgba = read_image(scratch / name)
                if hashlib.sha256(rgba[mask].tobytes()).hexdigest() != expected[name]:
                    mismatches.append(name)
                estimate += rgba[..., :3].astype(float) * SCALE
            estimate /= passes
            errors.append(float(100 * np.linalg.norm((estimate-reference)[mask]) / norm))
            # Match batches by index across passes, then take the median of the sums.
            durations.append(float(np.median([
                sum(stamps[method, seed, b, i] for i in range(passes)) for b in range(5)])))
            if seed == seeds[0]:
                images[method] = estimate.astype("<f4")
        results[method] = dict(error_percent=errors, gpu_ms=durations,
                               median_error_percent=float(np.median(errors)),
                               median_gpu_ms=float(np.median(durations)))
        print(f"{method:5}  RGB {np.median(errors):.5f}%   {np.median(durations):.4f} ms on this GPU")

    images["reference"] = reference
    for name, image in images.items():
        np.save(out / f"{name}.npy", image)
        preview(out / f"{name}.png", image)
    # The original Fig. 16 box, showing just the measured linear lamp component.
    crops = np.concatenate([image[122:186, 96:160] for image in images.values()], axis=1)
    preview(out / "details.png", crops.repeat(5, axis=0).repeat(5, axis=1))
    results["hash_mismatches"] = mismatches
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--fetch", action="store_true", help="Download missing pinned assets")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--frame", choices=[0], default=0, type=int, help="Single static camera")
    parser.add_argument("--passes", choices=[1, 4], default=4, type=int)
    parser.add_argument("--quick", action="store_true", help="Run only the Fig. 16 seed")
    parser.add_argument("--strict", action="store_true", help="Require bitwise agreement with the RTX 5080")
    args = parser.parse_args()
    assets, out = args.assets.resolve(), args.work.resolve()
    out.mkdir(parents=True, exist_ok=True)
    expected = json.loads((HERE / "sha256.json").read_text())
    prepare(assets, {"panels"}, fetch=args.fetch)
    seeds = SEEDS[:1] if args.quick else SEEDS
    with tempfile.TemporaryDirectory(dir=out) as temp:
        scratch = Path(temp)
        mask = geometry(assets / "teapot.zip", scratch)
        exe = compile_renderer(assets, scratch)
        subprocess.run([exe, scratch, assets / "converted", str(args.passes), *map(str, seeds)], check=True)
        mismatches = score(mask, scratch, out, seeds, args.passes, expected)
    if mismatches:
        print(f"{len(mismatches)} fingerprints differ. See {out / 'results.json'}.")
        if args.strict:
            raise SystemExit(1)
    else:
        print(f"Matched the G-buffer, camera, reference and {2 * len(seeds) * args.passes} lamp passes.")


if __name__ == "__main__":
    main()
