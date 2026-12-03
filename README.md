# Glint Integration

Core routines for deterministic glint integration on explicit microgeometry under area lights and environment maps. The examples construct their inputs procedurally. Bring your own tangent-space normals and linear HDR lighting to build tables for a renderer.

[Paper (PDF)](doc/paper/glints-paper-full.pdf) · [Rectangular lights](doc/area.md) · [Distributed IBL](doc/ibl.md) · [Solar highlights](doc/solar.md) · [ReSTIR](doc/restir.md) · [Source code](src/)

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

The [area-light module](doc/area.md) implements the per-face six-chord first pass. The IBL module includes an input-fitted partition and a CPU reference for distributed parent shading. The public examples cover a single generation of reservoir reuse. Their checks use analytic cases and generated inputs. The historical scenes, fitted parameters, hardware timings, peak refinement pipeline and full renderer are outside this release.
