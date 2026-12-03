# Rectangular light integration

[Source code](../src/area/)

The CPU reference takes a rectangle, a view direction and triangles carrying UV positions and projected normals. It returns the linear RGB response of one pixel. Run the procedural example from the repository root with `python src/area/example.py` after installing NumPy.

`rectangle_contour` receives a lamp center relative to the shading point, two perpendicular half axes and a view direction in the local tangent frame (surface normal +Z). It projects the four physical edges to the half-vector plane, splits two opposite edges, measures each chord's midpoint sagitta and shifts the support line by two thirds of that displacement. Adjacent shifted supports delimit a six-chord proxy reusable across all faces.

`face_mass` takes one triangle's three pairs of UV coordinates and three pairs of projected-normal coordinates. It clips the UV polygon against the footprint and the projected light, carrying both charts through each intersection. The clipped UV area and centroid give the first-pass Gaussian mass and mean projected normal. The footprint half extents equal three standard deviations. The Gaussian retains its original normalization after truncation. Concave, star-shaped contours use a fan partition and require a full-rank projected-normal map.

`shade_faces` sums the per-face, centroid-weighted RGB response using conductor Fresnel and Smith–GGX masking. The example exercises reversed UV winding, empty overlap, an analytic clipped area and the closed-form normal-incidence reflectance. Optical constants, light radiance and explicit faces are supplied by the caller.

This implementation illustrates the per-face first pass in double precision. Its domain is a rectangle fully above the horizon with a regular, star-shaped corrected contour. The research GPU renderer also has guarded support intersections, horizon fallbacks, angular candidate indexing, optional pixel-level optical merging, and a selective physical-edge peak refinement pass. Those stages and the reported GPU timings are outside this example's scope.

## Shader integration

`rectangle.hlsli` implements the contour construction and per-face integration in HLSL FP32. Prepare the contour once with `GlintAreaBuildContour`, then pass each triangle to `GlintAreaFaceMass`. Supply finite inputs, perpendicular half axes, and projected normals strictly inside the unit disk. Both functions return a validity flag so the renderer can select its own fallback for unsupported configurations. Multiply the returned mass by the optical response at the mean normal and the emitted radiance, then sum over faces.

On a Windows SDK developer shell with DXC on the path, compile the one-thread caller from the repository root with:

```powershell
dxc -T cs_6_0 -E main -Ges -WX -Fo "$env:TEMP/glint-area-example.dxil" src/area/example.hlsl
```

For the Python example's scene, upload three FP32 records `(0,0,-0.3,-0.2)`, `(1,0,0.4,-0.2)`, `(0,1,-0.3,0.45)` to structured buffer `t0` (16-byte stride), bind one writable float4 at `u0`, and dispatch (1,1,1). The Python reference predicts approximately `(0.320214, -0.00001721, -0.00000854, 1)` for the output. Shader compilation and Python numerical checks can run independently; the example leaves GPU resource binding and dispatch to the caller.
