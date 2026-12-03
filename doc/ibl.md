# Distributed environment lighting

[Source code](../src/ibl/)

This NumPy reference bakes an explicit material into a light-independent parent-cluster atlas. It evaluates the two-tap parent rule from the distributed HDR method. A camera move, an environment change or a new tangent frame uses the same material bake.

Run the procedural check from the repository root.

```sh
python src/ibl/demo.py
```

## Bake personal inputs

Supply a periodic floating-point normal field of shape `(height, width, 2)` in NumPy's `.npy` format. Store signed tangent-space XY components of unit normals on the upper hemisphere. Dimensions must be powers of two and at least two. For a normal map encoded as RGB colors, decode and normalize according to its tangent convention before storing XY. Supply the HDR as an `(H, W, 3)` equirectangular panorama in scene-linear radiance. Its vertical axis points toward world +Y at the top and longitude zero points toward −Z at the horizontal seam.

```sh
python src/ibl/atlas.py normals.npy material.npz --clusters 16
python src/ibl/environment.py panorama.npy environment.npz --size 64
```

Each texel contributes eight subtriangle samples. Deterministic median splits along the highest-variance projected-normal coordinate establish the directional partition. The bake measures each parent's global mean and covariance using all samples. Each 2×2-texel source cell accumulates mass and first moment; periodic, separable convolution integrates the three-sigma Gaussian over each cell. The spatial node spacing increases with filter width. A 1024² input uses the seven half-widths 0.5, 8, 16, 32, 64, 128 and 256 texels and spacings 2, 4, 4, 8, 8, 16 and 32. A small material uses the prefix whose support fits within half its smaller dimension.

## Use the baked tables

```python
import numpy as np
from src.ibl.environment import shade

with np.load("material.npz", allow_pickle=False) as atlas, np.load("environment.npz", allow_pickle=False) as env:
    mips = [env[f"mip_{i}"] for i in range(len(env.files))]
    rgb = shade(atlas, mips, uv=(12.25, 8.5), widths=(4, 8), view=(0, 0, 1))
    print(rgb)
```

`uv` and three-sigma support half-widths are in source texels. Queries wrap UV coordinates and clamp widths to the stored range. The runtime interpolates mass and its weighted normal displacement at four spatial points and four adjacent scale pairs. Each parent uses the resulting local center for reflection. The cubemap face Jacobian maps its global covariance to a major-axis tap pair and a minor-axis mip variance. Mips preserve solid-angle-weighted energy per face. The default optical factor uses Smith masking with roughness 0.04 and unit Fresnel reflectance. Pass `fresnel(cos_theta)` to supply an RGB material response and `frame` to supply tangent, bitangent and normal as rows in environment coordinates.

The float32 `layer_Y_X` arrays have layout [spatial Y, spatial X, parent, (mass, mass-weighted delta X, mass-weighted delta Y)]. Deltas are relative to `centers`. `covariance` stores XX, XY and YY. This CPU layout and input-fitted partition support inspection and do not require the historical model binaries. Float atlases can be large: about 2.7 GiB of layer data alone at 1024² with 128 parents. Start with 32² or 64² inputs. This path covers the parent two-tap rule. The adaptive four-child refinement, production GPU performance measurements and direct solar-core integral are separate techniques.

## Packed atlas on the GPU

From the repository root, pack the float atlas and compile the single-probe example with the Windows SDK DirectX Shader Compiler.

```sh
python src/ibl/pack.py material.npz material-packed.npz
dxc -T cs_6_0 -E main -Ges -I src/ibl -Fo t2_example.dxil src/ibl/t2_example.hlsl
```

| Binding | Data |
|---|---|
| t0, t1, t2 | Packed `words` (uint32), `layers` (4 uint32 per record), `supports` (float32). |
| t3 | Packed file's `covariance` array. Use a 12-byte structured buffer stride for its XX, XY, YY components. |
| t4, s0 | Linear-float cubemap with the baked mip levels, plus a bilinear sampler permitting all LODs. For an RGBA float texture, expand the stored RGB to RGBA with alpha 1. D3D face order is +X, −X, +Y, −Y, +Z, −Z. |
| b0 | Six 16-byte rows, in the order declared by `Probe`. Set counts from the packed file's `parents`, `padded_parents` and number of supports. UV is normalized, widths are three-sigma half-widths in texels, and the tangent frame rows are orthonormal environment-space vectors. |
| u0 | One float4 storing linear RGB and total decoded parent mass before renormalization. |

Dispatch one workgroup with a nonzero local view and nonnegative Smith roughness. `GlintParentRadiance` in `two_tap.hlsli` returns filtered incident radiance and the optical angles. The caller supplies material weighting, so an engine can evaluate its own RGB Fresnel while keeping the atlas unchanged. The example uses unit Fresnel and the same Smith term as the CPU path. It samples both major-axis endpoints, interpolating adjacent mips by variance with squared width `1 + 12 * minorVariance` in base-face texels. The CPU and GPU paths share the cubemap convention, while a hardware cubemap sampler controls seam filtering in the GPU path.
