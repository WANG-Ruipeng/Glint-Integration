# Teapot under sixteen panels

This reproduces the **Teapot** row of Fig. 15(a) and the direct lamp component of Fig. 16. The 384 × 384 camera is fixed. All 16 coplanar panels are visible from the 35,684 metal pixels. We integrate the undivided square separately at 128 segments per edge to compute a reference.

Run from the `gpu` directory with the [GPU prerequisites](../README.md). The first command downloads the pinned [Utah teapot](https://casual-effects.com/g3d/data10/common/model/teapot/teapot.zip), [Wu scratch map](https://github.com/lwwu2/glint24/tree/7021c83b7681f9208d62e3d74acaff8a3ba2fc3e/demo) and [RTXDI headers](https://github.com/NVIDIA-RTX/RTXDI-Library/tree/b67f61cd0bfa6792acbf5429bb29a68ee5cdd808). Omit `--fetch` once the assets are present.

```powershell
python -B panels/run.py --assets external --work work/panels --fetch
python -B panels/run.py --assets external --work work/first-pass --passes 1
```

Each run compiles the host and shaders, rebuilds the G-buffer, and renders the reference and both methods. `--quick` uses the first seed (218351) only. `--strict` requires bitwise agreement with the archived G-buffer, camera, reference and metal-mask RGBA passes. A different GPU or compiler can affect floating-point results. The panel budget also depends on the number of resident waves.

| Method | Four-pass relative RGB error | Archived GPU time |
|---|---:|---:|
| RTXDI Point | 171.76% | 3.233 ms |
| Panel | 0.142% | 0.165 ms |

The table shows six-seed medians on the RTX 5080. [RTXDI Point](point_guide.hlsl) estimates panel importance with 2,048 shifted Sobol samples and shades a point on the selected panel. [Panel](panel_guide.hlsl) integrates a shifted lattice on the [support queue](queue.hlsl), ranks the panels by RGB norm and uses [maximal coupling](resample.hlsl) to transport the selected ID. The two methods use separate histories. Each starts empty. The timing sums corresponding GPU batches across passes, then takes the median over five batches after one warm-up. Timings exclude geometry, the reference and readback.

- `results.json` gives seed order, measured errors, cumulative GPU times, medians and fingerprint mismatches. `times.csv` retains individual passes and batches. Batch -1 is the warm-up.
- `point.npy`, `panel.npy` and `reference.npy` hold the first seed's linear RGB images and the independent reference. PNG previews use one common exposure. The sparse lit pixels show direct glints only. The room, reflections and display compositing in the paper are outside this measurement.
- `details.png` shows RTXDI Point, Panel and reference from left to right in the 64 × 64 box starting at (96, 122), enlarged fivefold. Error is measured over the full metal mask using the relative L2 norm of the pass-averaged RGB image.
