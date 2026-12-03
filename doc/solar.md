# Compact solar highlights

[Source code](../src/solar/)

The outdoor method splits a compact group of bright panorama samples into a background and a positive RGB residual. For a linear RGB lat-long panorama, generate both parts with

```sh
python src/solar/prepare.py bake panorama.npy solar.npz --fraction 0.01
```

The threshold selects vertices above the given fraction of maximum luminance. For each selected vertex, interpolate between the two bordering background rows in that column, then clamp each channel to the input before subtracting. Use a threshold that isolates the solar highlight. A core crossing the longitude seam is supported. A selection reaching the first or last latitude row raises an error. Distributed lighting alone can use the cubemap path.

The output contains three arrays.

| Array | Layout | Meaning |
| --- | --- | --- |
| `background` | H × W × 3 float32 | Background RGB at the original texel centers. Use this as the environment for the background estimator. |
| `cell_xy` | N × 2 int32 | Upper-left sample index of each active bilinear cell. The right neighbor of the last column wraps. |
| `corner_rgb` | N × 4 × 3 float32 | Four residuals per cell ordered as (0,0), (1,0), (0,1), (1,1). |

Sample index (x,y) corresponds to longitude `2π(x+0.5)/W` and colatitude `π(y+0.5)/H`. In this project the unit direction is `(sin θ sin φ, cos θ, -sin θ cos φ)`. Adjacent cells share corner samples. For the six-vertex procedural sun there are twelve cells, including the transition to zero residual.

For each active cell, map a material triangle into its local affine chart. Pass its three XY chart coordinates to `GlintCellMoments` in [cell.hlsli](../src/solar/cell.hlsli). Pass the resulting integrals of 1, x, y and xy to `GlintSolarRGB` along with the four corner colors. The resulting RGB is integrated in chart area. Supply the chart-to-material area Jacobian and the material's footprint and optical weights to convert it to a shading contribution. Add the integrated core once to the background estimate. The included shader is the cell integration kernel; the renderer supplies the per-view chart and traverses the candidate faces.
