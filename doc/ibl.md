# Illumination-guided footprint quadrature (Sec. 4.1)

[Material bake](../src/ibl/atlas.py) | [Environment and shading](../src/ibl/environment.py) | [Shader](../src/ibl/igfq.hlsl) | [Tests](../src/ibl/demo.py)

Run `python src/ibl/demo.py` from the repository root. The demo shades the same footprint with and without refinement. It checks a flat mirror, a black and white illumination boundary, scale interpolation, group selection and child mass and centroid conservation.

## Bring your own material and lighting

Use a periodic float array of projected unit normals in `normals.npy` with shape `(H,W,2)`. Both dimensions must be powers of two. Supply signed tangent-space XY components strictly inside the unit disk. Start at 32 by 32 or 64 by 64. A 1024 by 1024 bake stores about 2.7 GiB of float atlas layers and needs additional working memory.

Use nonnegative linear RGB in a latitude-longitude `panorama.npy` with shape `(H,W,3)`. The top points along world +Y and the longitude seam lies at -Z. The paper uses 512 texels per cube edge. The example uses 64 to keep allocations small.

```sh
python src/ibl/atlas.py normals.npy material.npz
python src/ibl/environment.py panorama.npy lighting.npz --size 64
```

```python
import numpy as np
from src.ibl.environment import shade

with np.load("material.npz") as material, np.load("lighting.npz") as lighting:
    mips = [lighting[f"mip_{i}"] for i in range(len(lighting.files))]
    rgb = shade(material, mips, uv=(12.25, 8.5), widths=(4, 8), view=(0, 0, 1))
    print(rgb)
```

UV and three-sigma half-widths are in texels. The view points toward the camera in the local frame. The rows of `frame` give tangent, bitangent and normal in environment space. The default response uses aluminum Fresnel and Smith roughness 0.04. Set `fresnel=None` for a unit reflector or supply a function of the view-half cosine. Set `refine=False` to evaluate only the parent directions.

For a compact sun, use the [solar split](solar.md) first. Filter only the sky, bake the material with `--outdoor`, and use `shade_sky` in [integrate.py](../src/solar/integrate.py) to blend with direct UV quadrature. The outdoor atlas requires at least 32 texels on each axis.

## Mapping to Supplement S2.1

1. The bake uses the [same regularized triangles](area.md) as the area-light integrator. Eight subtriangle centroids per texel enter a warped 512 by 512 normal grid. Each occupied bin uses the nearest of the [128 fixed prototypes](../src/ibl/prototypes.csv). For each parent, 2 by 2 texel cells store mass and the first moment relative to its mean.
2. The bake fits integrated Gaussian kernels with a periodic linear position basis and a linear width basis, weighted uniformly in log width. Room uses half-widths 0.5, 8, 16, 32, 64, 128 and 256. The outdoor atlas uses the five intermediate widths. Small textures omit widths above half the shorter axis. At runtime a scale triangle chooses three layers, each interpolated at four spatial nodes. Interpolate mass and the first moment before dividing. Normalize the total to the retained Gaussian mass.
3. Project the residual covariance onto the cubemap face. The two filters share the minor variance, with separation along the major axis and a first-order shift for optical weighting. Compute luminance squared **before** resampling the panorama. Store it in alpha and filter all four channels with the same solid-angle weights.
4. Rank each parent by `dot(g,g)^2 * V * (dm^2 + dp^2)`. Here `g` is mass times RGB optical weight, `V` is filtered luminance variance and `dm,dp` are differences between adjacent mip levels at the two taps. Parent `k` belongs to group `(k % 32) // 2`. Keep the top eight of the 16 group winners. The child tilt preserves mass and local centroid. Give the child sum and parent pair equal weight. The atlas uses at most 128 x 2 + 8 x 8 = 320 directions.

This compact bake derives eight children per parent from three deterministic median splits on the input normals. It estimates between-centroid covariance at the fitted nodes, projects residual covariance onto the positive semidefinite cone and uses a pseudoinverse on degenerate axes. It rebuilds the material statistics for the supplied input. The original Wu-specific child tables and per-frame GPU measurements are outside this numerical example.

## Single-pixel HLSL example

```sh
python src/ibl/pack.py material.npz material-packed.npz
dxc -T cs_6_0 -E main -Ges -Fo igfq.dxil src/ibl/igfq.hlsl
```

Bind these arrays from the packed file, then dispatch one workgroup. The shader evaluates the ranking serially for readability. Floating-point packing, cubemap seam filtering and hardware interpolation can change the result relative to NumPy.

| Binding | Data |
| --- | --- |
| t0, t1, t2 | `words` (uint), `layers` (uint4) and `supports` (float) |
| t3 | `covariance` (XX, XY, YY), 12 bytes per parent |
| t4, s0 | RGBA cubemap in Direct3D face order and a bilinear sampler permitting all mips |
| t5 | `children` in parent-major order, 24 bytes per child for fraction, XY offset and symmetric covariance |
| t6 | `tilt`, 28 bytes per parent for inverse F, squared radius and D |
| b0 | Six 16-byte rows as declared in `Probe`. Set both parent counts to 128, the support count to the length of `supports` and use normalized UV |
| u0 | One float4 containing linear RGB and total decoded mass before normalization |
