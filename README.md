# Glint Integration

Core routines for deterministic glint integration on explicit microgeometry under area lights and environment maps. The examples construct their inputs procedurally. Bring your own tangent-space normals and linear HDR lighting to build tables for a renderer.

[Paper (PDF)](doc/paper/glints-paper-full.pdf) · [Paper experiments](#paper-experiments) · [Rectangular lights](doc/area.md) · [Distributed IBL](doc/ibl.md) · [Solar highlights](doc/solar.md) · [ReSTIR](doc/restir.md) · [Source code](src/)

## Quick start

Run from this directory with Python 3.12 and NumPy. The checks exercise the CPU references and the data formats.

```sh
python -m pip install -r src/requirements.txt
python src/check.py
```

If DirectX Shader Compiler is installed, pass its executable to also compile the shader examples with warnings treated as errors.

```sh
python src/check.py --dxc dxc
```

## Paper experiments

Run the three evaluation examples with the same NumPy installation. The inputs are included.

```sh
python experiments/run.py
```

| Paper result | What the script computes |
| --- | --- |
| Camera orbit (Fig. 9) | Relative luminance error on the four original 64 × 64 crops and strict eight-neighbor peak matches against the 64-segment reference. |
| Solar color ablation (Table 2) | The 12 solar cells from a 5 × 4 texel patch of the Kloofendal HDR. It integrates the bilinear radiance over solid angle and checks that the per-cell and single-color controls preserve RGB flux. |
| Reservoir shading (Fig. 16) | The kettle cost and error comparison from recorded CPU/GPU timings and errors for three scrambles per setting. For two receivers it sums visible columns of the 40 × 40 lamp contribution maps and reports the retained luminance at 25%, 50% and 75% visible area. |

To shade the two receivers again with the six-chord CPU reference, use Wu et al.'s original material. In their pinned checkout, run `python convert.py --input demo/scratched.exr --output converted` with the converter dependencies installed. Then run this command from the root of this repository. [Wu et al. material and converter](https://github.com/lwwu2/glint24/tree/7021c83b7681f9208d62e3d74acaff8a3ba2fc3e)

```sh
python experiments/render_receivers.py /path/to/glint24/converted/scratched/normal
```

The crops and tile integrals are linear renderer outputs. The solar input comes from Poly Haven's CC0 panorama. [Kloofendal 43d Clear](https://polyhaven.com/a/kloofendal_43d_clear)

## What to precompute

| When | Input | Generated data and use |
| --- | --- | --- |
| When the material changes | Periodic tangent-space unit-normal XY field | [Material atlas](doc/ibl.md) with parent mass, centroid and covariance for anisotropic footprints. Pack it for GPU lookup. Reuse it across lighting and view changes. |
| When the environment changes | Linear RGB lat-long panorama | [Cubemap and mip chain](doc/ibl.md) for the distributed two-tap rule. For a compact solar highlight, [separate the bright core and background](doc/solar.md) before shading. |
| For the environment-direction sampling baseline | Linear RGB panorama | [Environment alias table and solid-angle PDF](doc/restir.md). The background footprint-sampling path draws material variates directly. |
| At each receiving pixel | View, footprint samples, panel positions and emission | [Multi-light pilot bins and proposal](doc/restir.md). Retarget eligible source draws at the receiver, integrate the winning [area light](doc/area.md), then apply its finalized reservoir weight. |

To bake your own data, use a floating-point `normals.npy` of shape `(H, W, 2)` and a linear RGB `panorama.npy` of shape `(H, W, 3)`. The two images can have different dimensions. Normal texture dimensions must be powers of two. Use a new output filename for the packed atlas.

```sh
python src/ibl/atlas.py normals.npy material.npz --clusters 16
python src/ibl/pack.py material.npz material-gpu.npz
python src/ibl/environment.py panorama.npy lighting.npz --size 64
python src/restir/environment.py panorama.npy generated
```

The [area-light module](doc/area.md) implements the per-face six-chord first pass. The IBL module includes an input-fitted partition and a CPU reference for distributed parent shading. The public examples cover a single generation of reservoir reuse. The core checks use analytic cases and generated inputs.
