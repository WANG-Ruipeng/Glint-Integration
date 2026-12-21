# Mixed footprint quadrature (Sec. 4.1)

[Bake the material](../src/ibl/atlas.py) · [Shade a footprint](../src/ibl/environment.py) · [HLSL](../src/ibl/mixed.hlsl) · [Numerical checks](../src/ibl/demo.py)

A thin footprint can resolve individual scratches. A broad footprint can reuse a material atlas. Both paths evaluate the same reflected RGB signal. For a compact sun, [separate the solar cores](solar.md) first and use the remaining sky here.

## One pixel

Use a periodic power-of-two `H × W × 2` array of projected unit normals with signed XY inside the unit disk. Supply a nonnegative `H × W × 3` linear RGB panorama with +Y at the top and its longitude seam at −Z.

```sh
python src/ibl/atlas.py normals.npy material.npz
python src/ibl/environment.py panorama.npy lighting.npz --size 512
```

```python
import numpy as np
from src.ibl.environment import shade

with np.load("material.npz") as material, np.load("lighting.npz") as lighting:
    levels = [lighting[f"mip_{i}"] for i in range(len(lighting.files))]
    rgb = shade(material, levels, uv=(121.25, 84.5), widths=(4, 20))
```

Both `uv` and `widths` use 1/1024 of a texture period. Widths are three-sigma half-widths. The view points toward the camera in the local frame. The rows of `frame` give tangent, bitangent and normal in environment space. The default response uses aluminum Fresnel and Smith roughness 0.04. Use `fresnel=None` for a unit reflector.

## What the code evaluates

- **Direct quadrature.** A 2,048-point rank-one lattice with generator 857 samples the truncated Gaussian. Each sample interpolates one normal triangle and reads the base cubemap level. For half-widths `a,b` the atlas weight is `smoothstep(32,128,a*b) * smoothstep(1,4,min(a,b))`. Only the transition evaluates both paths.
- **Atlas.** Eight subtriangle centroids per texel feed a warped normal histogram. The default bake fits 128 clusters by count-weighted k-means. For Wu data use `--wu` to select the [fixed prototypes](../src/ibl/prototypes.csv) and XY range ±0.32. The [encoder](../src/ibl/pack.py) filters masses and first moments on 19 periodic grids, fits a shared 256-entry codebook and performs three sweeps of neighbor error feedback. A query projects each axis onto four Gaussian filters. We combine all 16 decoded moments before division, clamp offsets and normalize positive masses.
- **RGB contrast.** Each local mean and residual covariance generate two taps. A midpoint probe ranks parents using the squared optical gain times the sum of squared RGB contrast and four times squared midpoint deviation. Only the two taps contribute parent radiance. Each of 32 lanes refines its highest-scoring parent among four. This costs up to 448 radiance directions and 128 ranking probes.
- **Children.** Of 266 partitions of eight subclusters into six, we minimize within-group scatter and add it back to the covariances. Tilting fractions and shifting the child centers preserves the local centroid. The material sets the blend weight, 0.660 for Wu.

The NumPy bake uses deterministic median splits to initialize the eight subclusters and four parity classes for each feedback sweep. It keeps intermediate arrays in memory. Start with `python src/ibl/demo.py` for a small generated example. The checks use a reduced spatial grid and cube. The default material bake uses all 263,168 nodes. The CPU reference keeps RGB mips in floating point and may differ from the renderer's RGB9E5 filtering and precomputed material parameters.

## Shader inputs

Dispatch one 32-thread group for one query. Bind the arrays from `material.npz` in row-major order.

| Binding | Data |
| --- | --- |
| t0, t1, t2 | `header` (20 bytes per cluster), `codes` and `book` (uint) |
| t3 | `covariance` (float4, XX, XY, YY, padding) |
| t4, s0 | RGB cubemap in Direct3D face order and a bilinear sampler permitting all mips |
| t5, t6 | `children` and `tilt` (32-byte records, child-major order for children) |
| t7 | `normals` (R32_UINT, two 15-bit components and two regularization flags) |
| b0 | `Probe` holds `grid`, `scale`, `blend`, padding, normalized UV, half-widths in 1/1024 units, local view, roughness and frame |
| u0 | One float4 containing linear RGB and the unnormalized atlas mass, zero for direct-only queries |
