# Bilinear solar cores (Sec. 4.2)

[Panorama split](../src/solar/prepare.py) | [Footprint integration](../src/solar/integrate.py) | [Cell shader](../src/solar/cell.hlsli)

Run `python src/solar/prepare.py check` for numerical tests. To process your own linear RGB latitude-longitude panorama, use one of these two commands.

```sh
python src/solar/prepare.py bake panorama.npy solar.npz
python src/solar/prepare.py bake panorama.npy solar-reuse.npz --interpolate
```

## Splitting the input

The default (Sec. 4.2) selects the 3 x 2 vertex window maximizing the sum of squared luminance times texel solid angle. One border vertex on every side is required. Move the **entire RGB value** of each selected vertex into the core and zero it in the sky. Six vertices influence 12 bilinear cells. The outer border of the 5 x 4 core grid is zero.

The `--interpolate` variant is for the [ReSTIR experiment](restir.md) in Sec. 5. It interpolates the sky between the bordering rows of each column, capped by the input in each channel. Only the residual enters the core. Both splits reconstruct the original bilinear panorama before filtering. A compact light crossing the longitude seam requires rotating the panorama first and applying the corresponding rotation at shading time.

| Array | Shape | Contents |
| --- | --- | --- |
| `background` | H x W x 3 | Sky RGB for filtering or sampling |
| `cell_xy` | 12 x 2 | Upper-left vertex of each cell, in row-major order |
| `corner_rgb` | 12 x 4 x 3 | Core RGB in (0,0), (1,0), (0,1), (1,1) order |

## Shading a footprint

```python
from src.solar.prepare import build_solar_cells
from src.solar.integrate import solar_chart, shade_core, shade_sky

cells = build_solar_cells(panorama)
chart = solar_chart(cells, view, to_local)
core = shade_core(faces, view, chart, cells["corner_rgb"], center_uv,
                  half_extent, eta, extinction, alpha)
sky = shade_sky(center_uv, half_extent, atlas, uv_response)
rgb = sky + core
```

Use the [same faces and optical parameters as for a lamp](area.md). Supply a 3 x 3 rotation `to_local` from panorama directions to the receiver's tangent frame. Pixel (x,y) has longitude 2 pi (x+0.5)/W and colatitude pi (y+0.5)/H. Its direction is (sin(theta) sin(phi), cos(theta), -sin(theta) cos(phi)).

Central differences on the projected 5 x 4 half-vector grid give one affine chart per pixel. The chart and the projected face must be nonsingular. Each clipped cell uses the signed edge moments of 1, s, t and st (Supplement S1.3). The absolute inverse Jacobian converts cell area to UV area. The shader exposes these moments through `GlintCellMoments` and the integrated RGB through `GlintSolarRGB`.

For wide footprints, accumulate cell flux and evaluate the Gaussian and optics at the luminance-weighted mean of the overlap centroids on the face. If either half width falls below six texels, use three barycentric nodes per clipped triangle to integrate Gaussian times radiance and evaluate optics at each overlap's luminance centroid.

The sky callbacks both use **only** `cells["background"]`. The zero-argument `atlas()` evaluates [IGFQ](ibl.md) at the receiver. The vectorized `uv_response(uv)` returns N x 3 optical-weighted radiance values at N x 2 unwrapped UV positions. The wrapper handles Gaussian weights and blends a 512-point lattice with the atlas using the product of two smoothsteps from 8 to 16 texels. The separate Sec. 5 experiment uses its own sky estimator.
