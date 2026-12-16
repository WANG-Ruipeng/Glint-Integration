# Reproducing the examples

Run these commands from the repository root after [installing NumPy](../README.md#quick-start).

| Command | Inputs and output |
|---|---|
| `python experiments/pixel.py` | Generates eight texture triangles. Compares two estimates of the same lamp integral in linear RGB. |
| `python experiments/run.py` | Reads [inputs.npz](inputs.npz), recomputes the statistics below and checks them at the precision printed in the [paper](../doc/paper/glints-paper-full.pdf). |
| `python src/check.py` | Runs both examples and the numerical checks for all four methods. |

## What is measured

**Table 1 and Fig. 9.** The square-light test sums misses and extras over 32 frames and takes the largest relative peak-height error. The orbit test recomputes relative luminance error and matches peaks directly on four 64 × 64 crops at 0°, 4°, 8° and 12°. Each interior peak must reach 0.05 and strictly exceed its eight neighbors. The reference uses 64 segments per edge.

**Sec. 6.2 and Table 2.** For each of 32 frames, take the largest relative error over foreground RGB, foreground luminance and bright luminance. Report the worst frame and the mean temporal error over 31 adjacent pairs. In Room the timing order reverses on the second run. The solar check integrates the original five-by-four Kloofendal patch over solid angle. It verifies equal flux for the two constant-color controls with the interpolated sky. It does not rerender the image errors in Table 2.

**Figs. 13–14 and Sec. 6.3.** Compute relative RGB error as 100 times the square root of summed squared residual divided by reference energy. Compare one pass or four accumulated passes on the same metal mask. The 13.42× figure is the median of 30 paired time ratios over five views. For each moving blocker, pool penumbra errors over six poses and time the whole 64 × 64 window per pose. The solar reuse comparison on Bunny frame 16 holds the sky estimator fixed and changes only the sun.

## Data layout

Load `experiments/inputs.npz` with `numpy.load(path, allow_pickle=False)`. All times are archived GPU milliseconds from the RTX 5080. They cover the shading passes described in the paper and exclude geometry preparation and readback. The NumPy examples print no performance estimates for the current machine.

| Array | Axes and order |
|---|---|
| `orbit` | Wu CPU, six chords, reference × four angles × 64 × 64 linear luminances |
| `square` | Table 1 row × frame × (reference peaks, missed, extra, maximum height error in percent) |
| `square_ms` | Table 1 row × five batch means, each covering 32 frames |
| `hdr` | Room spread, Room IGFQ, Kloofendal IGFQ × frame × (RGB, luminance, bright luminance, temporal error in percent, peaks, misses, strong peaks, strong misses). Frame zero has no temporal score. |
| `hdr_ms` | Same three methods × original and reordered runs × nine batch means, each covering 32 frames |
| `solar_rgb` | Linear RGB patch at (612, 132) of the 1024 × 512 Kloofendal panorama |
| `panels` | One and four passes × kettle, helmet, teapot, camera, lens detail × point and panel × six paired trials × (squared residual, reference energy, time) |
| `blockers` | Strip and square × point, one test, up to four and up to 16 tests × six trials × (squared residual, reference energy, time) |
| `bunny` | Five paired trials × (direction time, cell time, direction error in percent, cell error in percent) after four passes |

## Scope and sources

The [material bake](../doc/ibl.md) uses the paper's 128 prototypes and fits child statistics to the supplied normals. The numerical examples work on regular, above-horizon lights and nonsingular solar charts. The ReSTIR example takes an ID-independent source choice and a visibility callback from the caller. The full GPU dispatch, scene traversal and original material-specific buffers are outside this package.

The front page shows the paper's workbench, Kloofendal and kettle renders. The [ToyCar](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea/Models/ToyCar) is by Guido Odendahl and Eric Chadwick (CC0). The [kettle mesh](https://www.blendswap.com/blend/7656) is by PrinterKiller (CC BY), via [Zeltner et al.](https://github.com/tizian/specular-manifold-sampling/tree/master/results/Figure_19_GlintsComparison/meshes), with new materials, lighting and camera. The [Bunny](https://graphics.stanford.edu/data/3Dscanrep/) is from the Stanford 3D Scanning Repository. The material and CPU comparison use [Wu et al.](https://github.com/lwwu2/glint24/tree/7021c83b7681f9208d62e3d74acaff8a3ba2fc3e). Poly Haven supplies [Small Empty Room 1](https://polyhaven.com/a/small_empty_room_1) and [Kloofendal 43d Clear](https://polyhaven.com/a/kloofendal_43d_clear) (CC0).
