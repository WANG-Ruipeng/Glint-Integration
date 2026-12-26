# Square light on the Wu scratch trajectory

This renderer evaluates all five rows of Table 1 and a 64-segment-per-edge reference at 800 × 800. Each image contains the direct contribution of the square light on the metal. The rest of the frame is black.

Run from the repository root after setting up the [GPU tools](../README.md).

```powershell
python gpu/reproduce.py area --fetch
python gpu/reproduce.py area --all
```

The first command downloads the pinned Wu scene and renders frame 0. The second renders the full 32-frame camera orbit using the same assets. Allow 4 GiB of temporary space and several minutes for the full reference. For an individual frame, use the lower-level entry point. Frame 13 contains the extra peak removed by competitor refinement.

```powershell
python gpu/area/run.py --assets external --work work/gpu/area13 --frame 13
```

Use `--no-reference` on the lower-level entry point to check image hashes without rendering the reference. The default `--batches 5` measures the five candidate methods after a warm-up for each frame.

## Reading the results

- `work/gpu/area/frame00/` contains a preview and a raw image per method for the first requested frame. Each raw image is a row-major array of 800 × 800 × 4 little-endian float32 values. The first three channels store linear RGB. The fourth is a shader auxiliary value.
- `quality.csv` compares SHA-256 of linear float32 luminance with [the original fingerprints](luminance.csv). When the reference is enabled, it also compares peak counts, misses, extras and maximum relative height error with the per-frame rows in [inputs.npz](../../experiments/inputs.npz). Peaks must reach 0.05 and strictly exceed all eight neighbors. Height error is evaluated at all reference peak coordinates. The tolerance is 0.000005 percentage points.
- `times.csv` contains GPU milliseconds from this run. The printed time is the median of the per-batch mean frame times. The timestamps include culling, shading and any refinement, excluding the camera, upload and readback. Batch −1 records the warm-up and reference. This standalone run uses a fixed method order. Hardware, load and scheduling affect its times.

The full trajectory contains 6,638 reference peaks. Six corrected chords should recover all of them with one extra peak. Refining competitors removes the extra. Refining maxima as well reduces the largest relative height error to 0.00622%.

## Matching the archived camera

The original camera used Python 3.12 and NumPy 1.26.4. On the RTX 5080 test machine, this combination reproduced all 160 luminance hashes. With Python 3.14.2 and NumPy 2.5.1, 80 float32 camera values across the 32 frames differed by one unit in the last place. Frame 0 still matched all five hashes. The full run matched 144 of 160, with differences on frames 5, 14, 15, 17 and 30. Regenerating the 64-segment references for those five frames reproduced the peak counts and height errors in all 25 rows within the stated tolerance.

For exact comparisons, use a separate environment for the area-light command. This reuses the same downloaded files. The `--strict` flag makes a fingerprint or metric mismatch fail the run. Different GPU and compiler versions can affect floating-point results.

```powershell
py -3.12 -m venv work/area-venv
./work/area-venv/Scripts/python.exe -m pip install numpy==1.26.4 Pillow==12.3.0
./work/area-venv/Scripts/python.exe gpu/reproduce.py area --all --strict
```

## Source map

[index.cpp](index.cpp) builds the material-only angular index. [square.hlsl](square.hlsl) culls pixels, prepares the [projected contour](contour.hlsli) and integrates [candidate triangles](candidates.hlsli). The four-chord controls use eight waves and the six-chord pass uses four. [detector.hlsl](detector.hlsl) identifies competitors or maxima for [physical-edge refinement](refine.hlsl). The queue has 1,024 slots and the host checks for overflow. [reference.hlsl](reference.hlsl) independently integrates a finely subdivided boundary. [renderer.cpp](renderer.cpp) dispatches all passes and records timestamps.
