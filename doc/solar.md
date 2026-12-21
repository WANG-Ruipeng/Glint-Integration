# Bilinear solar cores (Sec. 4.2)

[Split the panorama](../src/solar/prepare.py) · [Integrate a footprint](../src/solar/integrate.py) · [Shader](../src/solar/cell.hlsli)

For an outdoor panorama, separate compact sources before building the [sky cubemap](ibl.md). The sky and the integrated cores add in linear RGB.

```python
from src.ibl.environment import pyramid, shade
from src.solar.prepare import build_solar_cells
from src.solar.integrate import shade_core

cells = build_solar_cells(panorama)
levels = pyramid(cells["background"], size=512)
sky = shade(material, levels, uv, widths, view, frame, roughness)
sun = shade_core(faces, view, cells, uv, widths, eta, extinction, roughness, frame)
rgb = sky + sun
```

Use the same tangent frame and conductor for both terms. The rows of `frame` rotate world directions into local coordinates. The UV coordinates of the [material faces](area.md), footprint center and half-widths here use 1/1024 of a texture period. Rescale texel coordinates for maps of other sizes. Supply faces intersecting the footprint with nonsingular projected normals.

## Windows

The split ranks 3 × 2 windows by summed squared RGB norm weighted by texel solid angle. It wraps longitude and skips the pole rows. Each selection moves six vertices into the core and zeros them in the sky. Selection stops after three windows or when both shares of the original panorama fall below 1.5% of squared RGB and 0.5% of channel sum. If the first captures at least 90% of squared RGB, only one more window with at least 1.5% of squared RGB can qualify.

`python src/solar/prepare.py bake panorama.npy solar.npz` stores the sky as `background`, the first selected vertex (column, row) of each window as `origins`, and its 2 × 3 RGB samples as `vertices`. For the [controlled ReSTIR comparison](restir.md) only, `--interpolate` fills one window from its bordering rows, caps each channel by the input and stores the residual.

## Integrating the six vertices

A zero border extends each block to 5 × 4 vertices spanning 12 bilinear cells. The central differences of their projected half-vectors give one affine map per window. Each interior vertex contributes a separable tent. Integrating the six tents together groups shared terms across cells.

`tent_moments` and `GlintTentMoments` use Green's theorem on the clipped polygon. Within a row, nearly vertical edges use Simpson's rule. The other edges split at column knots, where three-point Gaussian quadrature integrates each polynomial exactly. For one window we use the luminance centroid of the integrated tents. For several we use their vertex positions weighted by integrated luminance. We convert area to UV and evaluate the Gaussian and optical response once per face and window.

Run `python src/solar/prepare.py check` for split, seam and integral checks.
