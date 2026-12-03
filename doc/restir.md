# Precomputation and reservoir reuse

[Source code](../src/restir/)

The area-light guide changes with the material footprint, view and light positions. Build it at each participating pixel. The optional environment-direction proposal depends only on the linear HDR image and can be built offline.

## Area lights

1. Draw material-footprint samples. Give each reflected world-space ray its linear RGB throughput (including material response and lamp emission). `bin_panel_hits` intersects these rays with a regular coplanar grid and accumulates one RGB estimate per panel. The grid center, oriented basis, half-width and pitch are caller inputs.
2. Call `panel_proposal` with these bins, the surface-to-center vectors, the unit shading normal and the unit view direction towards the camera. It blends normalized pilot luminance with a positive geometry-based proposal. With no pilot hits, the geometric proposal supplies all probabilities.
3. Call `draw_panel` at each source. Keep the panel ID and its original reciprocal proposal probability. The renderer determines which fresh local, neighbor and reprojected history draws are eligible at the receiving surface.
4. Pass those draws to `resample` with the **receiver's** proposal probability as the target. Evaluate the selected whole panel at that receiver and multiply its RGB integral by the returned weight.

For `M` admitted proposals, the receiver selects source `i` in proportion to `w_i = h_receiver(light_i) / q_source_i(light_i)`. The final multiplier is `sum(w_i) / (M * h_receiver(winner))`. This is the paper's single-generation light-ID experiment. The implementation accepts complete panel integrals from the shading caller. Mesh loading, drawing material normals from a footprint, visibility tests and camera reprojection belong to that caller.

## Environment lighting

For the background-plus-core method, draw fresh uniform material-footprint variates in the unit square and evaluate the background contribution. Use `SourceSample(uv, 1)` with `resample` at each source. A positive target such as floored luminance preserves support. Re-evaluate each selected UV in the receiver footprint, use its receiver target in another `resample`, and multiply the selected receiver background RGB by the returned weight. Add the separately integrated solar core once per receiver. Keep the imported reservoirs to one generation.

The optional environment-direction baseline instead samples solid angle from an HDR table. To prepare that table, supply a row-major `(height, width, 3)` linear RGB NumPy image. Run from the repository root with NumPy installed.

```sh
python src/restir/environment.py my-environment.npy generated/env
```

`env-pdf.bin` contains one little-endian float4 (linear RGB and density per steradian) per texel. `env-alias.bin` contains one little-endian uint2 per texel (the bit pattern of a float32 cutoff and a uint32 alias index). Buffers have no header. Pass the image dimensions to the consumer. The guide integrates a tent in texel coordinates, then multiplies by the row's exact texel solid angle before constructing the alias table. All-black maps use a uniform spherical proposal. `sample_direction` draws a texel with the alias table and samples uniformly in solid angle within it.

## Integration and checks

`reuse.hlsli` implements the streaming update and finalization in HLSL. The sample index can address a light ID or a caller-owned record of UV coordinates. For background ReSTIR, finalize each initial reservoir before reusing its selected candidate at another surface. Use a fresh uniform variate in `[0, 1)` with each update and strictly positive scalar targets.

```sh
python src/restir/check.py
dxc -T cs_6_0 -E main src/restir/check_reuse.hlsl -Fo check_reuse.dxil
```

The numerical checks reconstruct the marginal texel distribution from the packed table, bin procedural rays, enumerate all light-draw and replacement outcomes against the exact sum of four panels, and verify background/core normalization on a constant field. The HLSL check compiles a two-source compute entry. These checks use procedural data and measure no rendering times.
