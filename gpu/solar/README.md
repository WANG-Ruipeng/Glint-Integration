# Figure 18 · Solar integration with sky reuse

The renderer reproduces the paper's displayed pair on Stanford Bunny at frame 23. From the repository root, run

```powershell
python -B gpu/reproduce.py solar --fetch --strict
```

For the two independent crop references and error measurements, run

```powershell
python -B gpu/solar/run.py --assets external --work work/gpu/solar --reference --strict
```

The second command performs about 69 billion UV evaluations. Both commands rebuild the scene, compile the shaders and render full 800 × 800 images. The reference adds two 64 × 64 windows. Omit `--strict` to record differences from the original GPU fingerprints without requiring bitwise agreement. The converted material and HDR inputs are always verified.

## Experiment

The camera and the random seed (215227) stay fixed. Each method starts with empty history and accumulates four passes. Both use the same 256 local sky candidates per pass. [reservoir.hlsl](reservoir.hlsl) imports neighboring proposals and one generation of temporal history. The solar estimator changes independently.

- **Point** draws 32 stratified directions from six bilinear tents per pass. Each direction queries the material hierarchy down to its leaves.
- **Cells** integrates the same solar excess over 12 bilinear cells per pass. [cells.hlsl](cells.hlsl) clips each footprint and [moments.hlsli](moments.hlsli) evaluates the boundary integrals.

The reference directly samples the unsplit linear panorama. Each half uses 64 independently shifted groups of 65,536 Sobol samples per pixel. Relative RGB error is the Euclidean norm of the RGB residual divided by the norm of the mean of the halves. The published values for this seed are

| 64 × 64 region | Upper left | Point | Cells |
|---|---|---:|---:|
| A · sunlit scratch | (405, 313) | 1.217% | 0.172% |
| B · sky only | (360, 418) | 1.513% | 1.513% |

## Results

`point32.png` and `cells.png` share one exposure. Use `--keep-linear` to retain their little-endian RGBA32F buffers. `results.json` records fingerprints, GPU times and any requested reference scores. `times.csv` gives the four per-pass GPU times and their sum. The median covers five full-frame batches after one warm-up. This two-method run alternates order. The paper interleaved four methods, so timings can differ. Geometry, uploads, readback and references are outside the timestamps.

The [Kloofendal 43d Clear](https://polyhaven.com/a/kloofendal_43d_clear) environment comes from Poly Haven (CC0). `kloofendal.rgb.xz` stores the 1K linear input, losslessly compressed. The original Radiance HDR file has SHA-256 `5077cc68a6fe4d0606099f871a8fe47162dbc48956c7d8d952f43ab40442bb11`. The decompressed input and the paper run are identified in [expected.json](expected.json).
