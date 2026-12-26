# Mixed footprint quadrature on Bunny

The Room trajectory in §6.3 uses a 150° environment rotation and 32 camera positions. Figure 12 holds the camera at frame 0 and rotates the environment instead. All runs share the Wu material. Follow the [GPU setup](../README.md) and run from the repository root.

```powershell
python gpu/reproduce.py ibl --fetch
python gpu/reproduce.py ibl --all --strict
python gpu/ibl/run.py --assets external --work work/gpu/room90 --angle 90 --strict
```

The first command renders frame 0. The second renders the trajectory and checks the paper's spatial, temporal and peak metrics. For Fig. 12, choose `--angle 0`, `45`, `90` or `135`. For a single position on the trajectory, use `--frame 7` with the default angle. The lower-level command accepts `--no-reference` to check the Mixed image alone.

## What is rendered

1. [Bunny](bunny.py) reconstructs the original scan, UV seam, tangent frames and camera records. [The CPU bake](../bake/README.md) creates the 32.16 MiB material atlas and the 4 MiB packed normal map from the Wu texture. Each invocation builds these once and reuses them for every requested frame.
2. [Environment preparation](environment.py) projects the linear Room panorama onto six 512² faces and filters each level using the children's solid angles. The GPU reads ten RGB9E5 mip levels.
3. [Mixed](mixed.hlsl) compacts the foreground and dispatches one 32-lane wave per pixel. Thin footprints use 2,048 direct samples. Wide footprints query 128 clusters. Each lane refines one parent using the RGB contrast of two taps and the midpoint residual. The transition blends the two estimates.
4. [The independent reference](reference.hlsl) evaluates the original unpacked normals and bilinear panorama with two shifted 65,536-sample Sobol estimates, using seeds 591567 and 994317. Their mean gives the RGB reference. It does not use the material atlas or the filtered cube.

## Reading the output

The default directory is `work/gpu/ibl/`. The first requested frame has linear float32 RGB arrays and preview PNGs for Mixed and its reference. The background is black. The JSON file records individual frame fingerprints, timings, errors and peak counts. The [expected fingerprints](expected.json) cover the two reference halves separately, the camera records and the four-channel Mixed output. Its auxiliary channel stores the blend weight.

Over 32 frames the target is 0.718% worst spatial error, 4.003% mean temporal error and 94.41% peak F1. Spatial error takes the maximum over foreground RGB, foreground luminance and bright-pixel luminance. Temporal error compares adjacent luminance differences on the union of bright masks. Bright pixels have reference luminance of at least 0.05.

The [D3D12 timer](render.cpp) includes queue construction and indirect shading. It excludes CPU preparation, uploads, readback and reference rendering. Each frame has two warm-ups and five measurements. The historical experiments in §6.3 and Table S2 timed separate groups of methods. Use the [measurement replay](../../experiments/README.md) for those batch statistics.
