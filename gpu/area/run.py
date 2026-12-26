"""Render the 800 x 800 square-light ablations from Table 1 on D3D12."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from assets import prepare as prepare_assets
from camera import configuration, render
from support import build, dxc, preview

METHODS = ('raw4', 'fixed4', 'fixed6', 'ties', 'peaks')


def shaders(exe, dst):
    def shader(name, entry, slot, **defines):
        subprocess.run([exe, '-T', 'cs_6_0', '-Ges', '-O3', '-E', entry,
                        *(f'-D{k}={v}' for k, v in defines.items()),
                        HERE / f'{name}.hlsl', '-Fo', dst / f'{slot}.dxil'], check=True)

    def square(entry, slot, corrected=1, six=1, cone=0):
        shader('square', entry, slot, CORRECTED=corrected, SIX_CHORDS=six, CONE_ONLY=cone)

    square('ResetList', 0)
    square('WriteArgs', 1)
    square('CullPixels', 2)
    square('CullPixels', 3, cone=1)
    square('main', 4, corrected=0, six=0)
    square('main', 5, six=0)
    square('main', 6)
    shader('detector', 'Detect', 7, ALL_PEAKS=0)
    shader('detector', 'Detect', 8, ALL_PEAKS=1)
    shader('reduce', 'Args', 9, REDUCE=0)
    shader('refine', 'main', 10)
    shader('reduce', 'Reduce', 11, REDUCE=1)
    shader('reference', 'main', 12)


def prepare(scene, frames, work):
    cfg, mesh = configuration(scene)
    for frame in frames:
        dst = work / str(frame)
        dst.mkdir()
        records, _ = render(800, frame, mesh, cfg)
        records.tofile(dst / 'geometry.bin')


def maxima(y):
    # Strict maxima with a luminance threshold of 0.05.
    ring = np.pad(y, 1, constant_values=-np.inf)
    keep = y >= .05
    for row, col in np.ndindex(3, 3):
        if (row, col) != (1, 1):
            keep &= y > ring[row:row+800, col:col+800]
    return keep


def image(folder, name, save):
    raw = folder / (name + '.rgba')
    rgba = np.fromfile(raw, dtype='<f4').reshape(800, 800, 4)
    if not np.isfinite(rgba).all():
        raise ValueError(f'Nonfinite output for {name}')
    if save:
        save.mkdir(exist_ok=True)
        shutil.copyfile(raw, save / raw.name)
        preview(save / (name + '.png'), rgba, exposure=1.)
    r, g, b = rgba[..., :3].transpose(2, 0, 1)
    return (r * .2126 + g * .7152) + b * .0722


def report(frames, work, output, reference, strict):
    with (HERE / 'luminance.csv').open() as fp:
        hashes = {int(row['frame']): row for row in csv.DictReader(fp)}
    with np.load(HERE.parents[1] / 'experiments/inputs.npz', allow_pickle=False) as data:
        expected = data['square']
    samples = []
    results = []
    for frame in frames:
        folder = work / str(frame)
        save = output / f'frame{frame:02}' if frame == frames[0] else None
        with (folder / 'times.csv').open() as fp:
            samples.extend(dict(frame=frame, **row) for row in csv.DictReader(fp))
        if reference:
            truth = image(folder, 'reference', save)
            rp = maxima(truth)
            if not rp.any():
                raise ValueError('The reference contains no peaks.')
        for i, name in enumerate(METHODS):
            y = image(folder, name, save)
            sha = hashlib.sha256(y.tobytes()).hexdigest()
            row = dict(frame=frame, method=name, luma_sha256=sha, hash_match=sha == hashes[frame][name])
            if reference:
                ap = maxima(y)
                height = float((100 * np.abs(y[rp]-truth[rp])/truth[rp]).max())
                values = [int(rp.sum()), int((rp & ~ap).sum()), int((ap & ~rp).sum()), height]
                row.update(zip(('peaks', 'missed', 'extra', 'max_height_pct'), values))
                row['metrics_match'] = np.allclose(values, expected[i, frame], atol=5e-6, rtol=0)
            results.append(row)
    for filename, rows in [('times.csv', samples), ('quality.csv', results)]:
        with (output / filename).open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    print('Table 1    ms  ' + ('  missed    extra   max height error (%)' if reference else ''))
    for name in METHODS:
        # Exclude the warm-up (-1). Summarize the mean frame time of each batch.
        timings = {}
        for sample in samples:
            if sample['method'] == name and int(sample['batch']) >= 0:
                timings.setdefault(sample['batch'], []).append(float(sample['gpu_ms']))
        ms = np.median([np.mean(batch) for batch in timings.values()])
        line = f'{name:7} {ms:7.3f}'
        if reference:
            rows = [row for row in results if row['method'] == name]
            line += (f"  {sum(row['missed'] for row in rows):7}  {sum(row['extra'] for row in rows):7}"
                     f"     {max(row['max_height_pct'] for row in rows):.5f}")
        print(line)
    matches = sum(row['hash_match'] for row in results)
    print(f'{matches}/{len(results)} archived luminance hashes match.')
    if matches != len(results):
        print('For the original camera use Python 3.12 and NumPy 1.26.4 (see gpu/area/README.md).')
    if reference:
        n = sum(row['metrics_match'] for row in results)
        print(f'{n}/{len(results)} rows match the archived peak counts and height error.')
    if strict and (matches != len(results) or (reference and n != len(results))):
        raise RuntimeError(f'Output differs from the paper archive. See {output / "quality.csv"}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--frame', type=int, choices=range(32), default=0)
    selection.add_argument('--all', action='store_true', help='render the full 32-frame trajectory')
    parser.add_argument('--fetch', action='store_true', help='download missing pinned scene inputs')
    parser.add_argument('--batches', type=int, default=5)
    parser.add_argument('--no-reference', action='store_true', help='skip the 64-segment reference')
    parser.add_argument('--strict', action='store_true', help='fail on hash or metric differences')
    args = parser.parse_args()
    if args.batches < 1:
        parser.error('--batches must be positive')
    frames = range(32) if args.all else [args.frame]
    assets = args.assets.resolve()
    output = args.work.resolve()
    output.mkdir(parents=True, exist_ok=True)
    material = assets / 'converted'
    scene = assets / 'wu/demo'
    prepare_assets(assets, ['area'], fetch=args.fetch)
    with TemporaryDirectory(dir=output) as temp:
        work = Path(temp)
        build(HERE / 'index.cpp', work / 'index.exe')
        build(HERE / 'renderer.cpp', work / 'renderer.exe', libs=['d3d12.lib', 'dxgi.lib'])
        shaders(dxc(), work)
        subprocess.run([work / 'index.exe', material / 'normal', work], cwd=work, check=True)
        prepare(scene, frames, work)
        subprocess.run([work / 'renderer.exe', material, str(frames[0]), str(frames[-1]),
                        str(args.batches), str(int(not args.no_reference))], cwd=work, check=True)
        report(frames, work, output, not args.no_reference, args.strict)


if __name__ == '__main__':
    main()
