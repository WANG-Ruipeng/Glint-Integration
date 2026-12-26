# Reproducing the GPU experiments

Build the D3D12 shaders, shade the original camera views and compare the linear outputs with the [paper](../doc/paper/glints-paper-full.pdf). Each experiment renders from geometry, materials and lights. The archived fingerprints serve as checks after rendering.

## Quick start

Use Windows x64, an NVIDIA GPU with 32-lane waves, Visual Studio 2022 with the x64 C++ tools, and a Windows SDK with DirectX Shader Compiler (Shader Model 6.6). The test configuration used an RTX 5080, driver 591.86, MSVC 14.42, SDK 10.0.26100.0 and Python 3.14.2. Allow 4 GiB of scratch space for the full square-light trajectory.

From the repository root in PowerShell, create a separate environment for the GPU tools.

```powershell
py -3.14 -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install -r gpu/requirements.txt
.\.venv-gpu\Scripts\python.exe gpu/reproduce.py smoke --fetch
```

Use that interpreter as `python` in the examples below. The first run downloads the missing inputs and verifies each file before use. On a machine with the same hardware and software, add `--strict` to require matching fingerprints. Without it, inspect the reported image differences and numerical errors. Input checks always apply.

## What to run

| Command | Experiment | Output to inspect |
|---|---|---|
| `python gpu/reproduce.py area` | [Table 1](area/README.md), frame 0 of the Wu square-light trajectory | All five estimators, a 64-segment-per-edge reference, peak counts and height errors |
| `python gpu/reproduce.py ibl` | [§4.1 and §6.3](ibl/README.md), Bunny under Room | [Material bake](bake/README.md), Mixed shading, two independent 65,536-sample reference halves and relative RGB error |
| `python gpu/reproduce.py panels` | [Fig. 15(a) and Fig. 16](panels/README.md), Teapot | RTXDI Point and Panel, four passes from empty history, six seeds and a 128-segment-per-edge reference |
| `python gpu/reproduce.py solar` | [Fig. 18](solar/README.md), Kloofendal, frame 23 | A four-pass comparison of 32 solar directions and 12 integrated cells with identical sky reuse |

The smoke test runs the four entries in order and uses one seed for the teapot. The individual commands accept `--fetch` as well. To run the full Room and square-light trajectories, append `--all` to the corresponding command. For exact Table 1 fingerprints across all 32 frames use the [original NumPy camera environment](area/README.md). For the two slower solar reference crops use the [solar reference command](solar/README.md).

Each experiment writes previews and statistics under `work/gpu/<case>/` and removes its temporary compiler and rendering files. A new invocation of the same experiment rewrites its result files. Pass `--work <directory>` to select a different output root. The standalone timers record local GPU work. Use the [archived measurements](../experiments/README.md) for the paper's paired timing schedules.

## Inputs and offline use

To prepare all inputs once, run `python gpu/reproduce.py assets --fetch`. Copy the resulting `external/` directory to the offline machine and omit `--fetch`. Set `GLINT_ASSETS` or use `--assets <directory>` to reuse an existing collection. The [input manifest and converter](assets.py) lists URLs and SHA-256 values. An existing file with the wrong hash causes the command to stop.

| Path under the asset directory | Source and use |
|---|---|
| `wu/demo/{scene1.xml,surface.obj,scratched.exr}` | [Wu et al., glint24](https://github.com/lwwu2/glint24/tree/7021c83b7681f9208d62e3d74acaff8a3ba2fc3e/demo). The converter reconstructs `converted/normal` and `converted/bound2` directly from the pinned height map. A verified pair of converted files can replace the EXR. |
| `bunny.tar.gz` | [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/), member `bunny/reconstruction/bun_zipper_res2.ply` |
| `teapot.zip` | [Utah Teapot from the G3D dataset](https://casual-effects.com/g3d/data10/common/model/teapot/teapot.zip) |
| `RTXDI-Library-b67f61cd0bfa6792acbf5429bb29a68ee5cdd808.zip` | [NVIDIA RTXDI Library](https://github.com/NVIDIA-RTX/RTXDI-Library/tree/b67f61cd0bfa6792acbf5429bb29a68ee5cdd808), headers used by the panel experiment |

The two CC0 panoramas from Poly Haven, [Small Empty Room 1](https://polyhaven.com/a/small_empty_room_1) and [Kloofendal 43d Clear](https://polyhaven.com/a/kloofendal_43d_clear), are included as losslessly compressed 1K linear RGB inputs. The original call sites use fixed exposures and camera poses. The source-specific terms for external assets remain with their publishers.

## Scope

These four experiments reproduce the measured direct illumination. They do not reconstruct display composites or every scene and ablation. In particular, the OpenPBR and ALab scenes in Fig. 1 and Fig. S10, the 4K moving-blocker sweep, and the multi-material transfer suite are outside this GPU package. The [measurement replay](../experiments/README.md) covers the Fig. 1 timings and selected 4K measurements.
