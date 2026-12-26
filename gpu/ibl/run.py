"""Render the 800 x 800 Bunny under Room with the paper's Mixed footprint rule."""
import argparse
import csv
import json
import lzma
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bunny
import camera
import environment
from assets import prepare
from support import build, digest, dxc, preview

CUBE = "36e1a7e55b30e880e535f8e6904e9df87ff5ae8c4ae3a481d509d1fed4ad8334"


def compile_renderer(work):
    build(HERE/"render.cpp", work/"room.exe", libs=["d3d12.lib", "dxgi.lib"])
    for i, entry in enumerate(("ClearCoverage", "Coverage", "Mixed", "Reference")):
        src = HERE/("reference.hlsl" if entry == "Reference" else "mixed.hlsl")
        subprocess.run([dxc(), "-O3", "-T", "cs_6_6", "-E", entry, src,
                        "-Fo", work/f"{i}.dxil"], check=True)


def relative(pred, ref):
    return float(100*np.sqrt(np.sum((pred-ref)**2, dtype="f8") /
                             max(1e-30, np.sum(ref**2, dtype="f8"))))


def luma(rgb):
    return rgb[...,0]*.2126 + rgb[...,1]*.7152 + rgb[...,2]*.0722


def peaks(y, fg):
    found = fg & (y >= .05)
    padded = np.pad(y, 1, constant_values=-np.inf)
    for i in range(3):
        for j in range(3):
            if (i,j) != (1,1):
                found &= y > padded[j:j+800,i:i+800]
    return found


def compare(row, fg, rgb, ref, prev):
    y, yp = luma(ref), luma(rgb)
    bright = fg & (y >= .05)
    peak, pred = peaks(y, fg), peaks(yp, fg)
    row.update(rgb=relative(rgb[fg], ref[fg]), y=relative(yp[fg], y[fg]),
               bright_y=relative(yp[bright], y[bright]), peaks=int(peak.sum()),
               missed=int((peak & ~pred).sum()), extra=int((pred & ~peak).sum()))
    if prev:
        mask = bright | prev["bright"]
        row["temporal"] = relative((yp-prev["yp"])[mask], (y-prev["y"])[mask])
    prev.update(bright=bright, y=y, yp=yp)


def render(args, work):
    assets = args.assets.resolve()
    out = args.work.resolve()
    check = json.loads((HERE/"expected.json").read_text(encoding="utf-8"))
    scene, _ = camera.configuration(assets/"wu/demo")
    scene["rect_half"] *= 2
    model, _ = bunny.mesh(assets)
    compile_renderer(work)
    bake = [sys.executable, "-B", HERE.parent/"bake/run.py", "--assets", assets, "--work", work]
    subprocess.run(bake + (["--strict"] if args.strict else []), check=True)
    room = work/"room.rgb"
    room.write_bytes(lzma.decompress((HERE/"room.rgb.xz").read_bytes()))
    environment.prepare(room, work, not args.no_reference)
    cube_match = digest(work/"cube9.bin") == CUBE
    if not cube_match:
        print("Room cube differs from the archived RGB9E5 cube.", flush=True)
    frames = range(32) if args.all else [args.frame]
    rows, prev = [], {}
    for f in frames:
        expected = check[f"{args.angle}-{f}"]
        gb, _ = camera.render(800, f, model, scene)
        gb.tofile(work/"frame.bin")
        subprocess.run([work/"room.exe", work, assets/"converted/normal",
                        str(args.angle), str(int(not args.no_reference))], check=True)
        row = dict(frame=f, angle=args.angle, gbuffer=digest(work/"frame.bin"),
                   sha256=digest(work/"mixed.rgba"))
        images = {}
        for key in (["mixed"] if args.no_reference else ["mixed", "refA", "refB"]):
            path = work/(key+".rgba")
            if key != "mixed":
                row[key] = digest(path)
            images[key] = np.fromfile(path, "<f4").reshape(800,800,4)[...,:3]
            if not np.isfinite(images[key]).all():
                raise RuntimeError(f"Nonfinite RGB in {key}")
        row["matched"] = cube_match and all(row[k] == expected[k] for k in row if k in expected)
        with (work/"timing.csv").open() as stream:
            times = [float(r["gpu_ms"]) for r in csv.DictReader(stream) if int(r["batch"]) >= 0]
        row["gpu_ms"] = float(np.median(times))
        row["batches_ms"] = times
        rgb = images["mixed"]
        if not args.no_reference:
            ref = (images["refA"] + images["refB"]) * .5
            compare(row, gb.reshape(800,800,5,4)[:,:,0,3] == 1, rgb, ref, prev)
            row["paper_rgb"] = expected["rgb"]
            if f == frames[0]:
                preview(out/"reference.png", ref)
                np.save(out/"reference.npy", ref)
        if f == frames[0]:
            preview(out/"mixed.png", rgb)
            np.save(out/"mixed.npy", rgb)
        rows.append(row)
        status = "match" if row["matched"] else "different"
        message = f"Room {args.angle} deg, frame {f:02}: {status}, {row['gpu_ms']:.4f} ms"
        if "rgb" in row:
            message += f", RGB error {row['rgb']:.6f}%"
        print(message, flush=True)
    result = dict(cube_match=cube_match, frames=rows)
    if not args.no_reference:
        worst = max(max(r[k] for k in ("rgb","y","bright_y")) for r in rows)
        hits = sum(r["peaks"]-r["missed"] for r in rows)
        f1 = 200 * hits / max(1, 2*hits + sum(r["extra"]+r["missed"] for r in rows))
        result.update(worst_spatial=worst, peak_f1=f1)
        if args.all:
            dt = float(np.mean([r["temporal"] for r in rows[1:]]))
            result["mean_temporal"] = dt
            print(f"Room, 32 frames: spatial {worst:.3f}%, temporal {dt:.3f}%, peak F1 {f1:.2f}%")
            if args.strict and (round(worst,3),round(dt,3),round(f1,2)) != (.718,4.003,94.41):
                raise RuntimeError("Room statistics differ from the paper")
    (out/"results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    if args.strict and not all(r["matched"] for r in rows):
        raise RuntimeError(f"Some fingerprints differ. See {out/'results.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="download missing pinned assets")
    parser.add_argument("--work", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--frame", type=int, choices=range(32), default=0)
    mode.add_argument("--all", action="store_true")
    parser.add_argument("--angle", type=int, choices=[0,45,90,135,150], default=150)
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--strict", action="store_true", help="require matching archive fingerprints")
    args = parser.parse_args()
    if args.angle != 150 and (args.all or args.frame != 0):
        parser.error("The four lighting rotations in Fig. 12 use camera frame 0")
    prepare(args.assets.resolve(), ["ibl"], fetch=args.fetch)
    args.work.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.work) as temp:
        render(args, Path(temp).resolve())


if __name__ == "__main__":
    main()
