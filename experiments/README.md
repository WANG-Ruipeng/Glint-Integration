# Reproducing the examples

Run these commands from the repository root after [installing NumPy](../README.md#quick-start).

| Command | Inputs and output |
|---|---|
| `python experiments/pixel.py` | Compares a square lamp and 16 coplanar panels over eight triangles, then adds a moving-strip test at one pose. |
| `python experiments/run.py` | Reads [inputs.npz](inputs.npz) and [measurements.json](measurements.json), recomputes the statistics below and checks them at the precision printed in the [paper](../doc/paper/glints-paper-full.pdf). |
| `python src/check.py` | Runs both examples and the numerical checks for all three methods. |

## Fig. 1

The [4K comparison](../doc/paper/glints-paper-full.pdf#page=1) times direct shading of the metal over the full 3840 × 2160 frame. The 128 × 128 insets show detail. The paper measures glint RGB error in separate 320 × 320 windows. This example recomputes the times only.

Each row of `point_*_ms` in `measurements.json` stores one Room evaluation followed by four lamp passes from empty history. Sum each row and take the median over 31 batches after three warm-ups. RTXDI Point uses 16 panels and 2,048 probes per pass on the shade. The wrench uses 2,400 probes to approach our GPU time. The 2,048-probe control takes 222.17 ms.

Wu and our integrator are paired by time. We take medians over 25 CPU wall times (Wu, 24 threads) and 31 GPU times (ours). We use six chords for the square and share the Room term with RTXDI Point. Room uses 32 UV samples on the shade and two filtered directions per cluster on the wrench. Timings exclude geometry, shared visibility, indirect reflections, composition, display and readback.

## What is measured

**Table 1 and Fig. 8.** The square-light test sums misses and extras over 32 frames and takes the largest relative peak-height error. The orbit test recomputes relative luminance error and matches peaks directly on four 64 × 64 crops at 0°, 4°, 8° and 12°. Each interior peak must reach 0.05 and strictly exceed its eight neighbors. The reference uses 64 segments per edge.

**Secs. 6.1, 6.3 and 6.4, Table 2.** For each of 32 frames, take the largest relative error over foreground RGB, foreground luminance and bright luminance. Report the worst frame and the mean temporal error over 31 adjacent pairs. For each timing run, take the median of five 32-frame batch means, then average the two runs. The solar check integrates the original five-by-four Kloofendal patch over solid angle. It verifies equal flux for the two constant-color controls with the interpolated sky. It does not rerender the image errors in Table 2.

**Secs. 6.3 and 6.4.** Compute relative RGB error as 100 times the square root of summed squared residual divided by reference energy. With fixed visibility, Figs. 14 (top) and 15(a) compare one or four passes on the same metal mask. The median of 30 paired time ratios gives the four-pass speedup. With moving blockers, Table S5 averages per-setting medians over seven 720p and five 1080p settings. Fig. 15(b) uses the same schedule for both 4K methods and averages over the 23 settings with nonzero sampled reference energy. The last two rows are the square and strip blockers in Fig. 19. The check uses full-frame errors. The Bunny frame 16 comparison holds sky reuse fixed and changes only the solar estimator.

**Table S1.** The 19 grids in [layers](../src/ibl/pack.py) contain 263,168 nodes. The renderer stores 128 bytes per node and another 36,352 bytes for headers, codes and directions. Only the packed normals scale with texture resolution, at four bytes per texel. These figures cover the material before alignment and exclude lights, frame buffers and temporary build memory. The `builds` records give byte counts and one cold CPU build per map on a Core Ultra 9 285K, starting from decoded normals and excluding upload.

**Table S2.** For each ranking rule, `ranking` in [measurements.json](measurements.json) stores two runs of five GPU batch means and 32 frame records. Frame fields are RGB, luminance, bright luminance and temporal errors in percent, then reference peaks, misses and extras. Frame zero has no temporal score. Pool peak counts across all frames for F1. Room uses the same images for the timing in Sec. 6.3 (0.530 ms) and the separate ranking experiment (0.522 ms).

## Data layout

Load `experiments/inputs.npz` with `numpy.load(path, allow_pickle=False)`. All times in this array archive are GPU milliseconds from the RTX 5080. They cover the shading passes described in the paper and exclude geometry preparation and readback. The NumPy examples print no performance estimates for the current machine.

| Array | Axes and order |
|---|---|
| `orbit` | Wu CPU, six chords, reference × four angles × 64 × 64 linear luminances |
| `square` | Table 1 row × frame × (reference peaks, missed, extra, maximum height error in percent) |
| `square_ms` | Table 1 row × five batch means, each covering 32 frames |
| `hdr` | Room and Kloofendal mixed quadrature × frame × (RGB, luminance, bright luminance, temporal error in percent, peaks, misses, strong peaks, strong misses). Frame zero has no temporal score. |
| `hdr_ms` | Same two environments × two timing runs × five batch means, each covering 32 frames |
| `solar_rgb` | Linear RGB patch at (612, 132) of the 1024 × 512 Kloofendal panorama |
| `panels` | One and four passes × kettle, helmet, teapot, camera, lens detail × point and panel × six paired trials × (squared residual, reference energy, time) |
| `fixed` | 12 settings × Cells, equal strata, color strata × three paired trials × (squared residual, reference energy, time) |
| `adaptive` | 13 planes, eight moving objects and two planar blockers × (Cells error, Adaptive error, Cells time, Adaptive time), medians of six trials per setting |
| `bunny` | Five paired trials × (direction time, cell time, direction error in percent, cell error in percent) after four passes |

## Scope and sources

The [material bake](../doc/ibl.md) uses 128 fixed prototypes on Wu and fits clusters for other materials. The numerical examples work on regular, above-horizon lights and nonsingular solar charts. The ReSTIR example takes an ID-independent source choice and a visibility callback from the caller. For the D3D12 dispatch, material construction, public inputs and image comparisons, see the [four GPU experiments](../gpu/README.md). The 4K showcase scenes are outside this package.

The [front page](../README.md) shows the lampshade and wrench (Fig. 1), the reflection construction (Fig. 2), the square light test (Fig. 6), the Kloofendal Bunny (Fig. 18) and the helmet, teapot and camera rail (Fig. 16). The camera rail crop corresponds to *Lens detail* in Fig. 15a.

OpenPBR Shader Playground Copyright 2024 Adobe. All rights reserved.

Netflix Animation Studios ALab Copyright 2025 Netflix, Inc. All rights reserved.

Scene terms for [OpenPBR Shader Playground](https://dpel.aswf.io/openpbr-shader-playground/openpbr-shader-playground-license/) and [ALab](https://dpel.aswf.io/alab/alab-license/). The scene packages are distributed by the Digital Production Example Library.

The [ToyCar](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea/Models/ToyCar) is by Guido Odendahl and Eric Chadwick (CC0). The [kettle mesh](https://www.blendswap.com/blend/7656) in Fig. 14 is by PrinterKiller (CC BY), via [Zeltner et al.](https://github.com/tizian/specular-manifold-sampling/tree/master/results/Figure_19_GlintsComparison/meshes), with new materials, lighting and camera. The [Bunny](https://graphics.stanford.edu/data/3Dscanrep/) is from the Stanford 3D Scanning Repository. The material and CPU comparison use [Wu et al.](https://github.com/lwwu2/glint24/tree/7021c83b7681f9208d62e3d74acaff8a3ba2fc3e). Poly Haven supplies [Small Empty Room 1](https://polyhaven.com/a/small_empty_room_1) and [Kloofendal 43d Clear](https://polyhaven.com/a/kloofendal_43d_clear) (CC0).
