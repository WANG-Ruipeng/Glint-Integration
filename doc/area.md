# Rectangular lights (Sec. 3)

[NumPy reference](../src/area/rectangle.py) | [Shader](../src/area/rectangle.hlsli) | [Numerical checks](../src/area/example.py)

Run `python src/area/example.py` at the repository root. The example shades one triangle, tests peak selection, and compares the refined projected area with a known solid angle.

## Pixel inputs

Work in the receiver's tangent frame, with +Z along the macro normal. The lamp center is relative to the receiver. Its half axes are perpendicular vectors. The view points toward the camera. Each material face is a pair of 3 x 2 arrays of UV positions and projected unit normals (the tangent XY components). Use `texel_faces(normals, x, y)` to split an integer texel and regularize singular projected triangles. Supply UV positions and footprint half widths in texels. A half width equals three Gaussian standard deviations. The density retains its original normalization after clipping.

## First pass

1. Call `rectangle_contour(center, half_u, half_v, view)` once per pixel. It bisects the two physical edges parallel to the first axis, projects all six segments to half-vector XY and shifts each support line by two thirds of the signed midpoint height. The optional `chords` argument also accepts 4 or 8.
2. For each triangle, `face_mass` clips to the pixel footprint and the corrected contour while carrying both charts. For a concave star-shaped contour it sums a partition into convex pieces. The UV area times the Gaussian at the centroid gives the face mass.
3. `shade_faces` bounds the normal lift, view, incident cosine and reflected horizon over the contour box. If these remain positive, it evaluates conductor Fresnel, Smith masking and the directional factor once at the mass-weighted mean normal. Otherwise it evaluates them per face. Pass `merge=False` for the per-face control.

## Selective refinement

Apply `peak_mask` to the first-pass **linear luminance** image. Supplement S1.6 uses threshold 0.05 and relative tolerance 0.002. Near ties enqueue their competing neighbors. The peak-height variant (`peak_height=True`) also checks every strict maximum above threshold.

At each selected pixel **replace** the first pass with `refine_faces`. Give it the original physical lamp and all footprint faces. A first-pass contour can miss a strip that refinement needs. The procedure starts at the unshifted corners. Bisecting each edge gives a signed triangle between parent and child chords. Clipped fan triangles use seven-point Dunavant quadrature. Only the last subdivision receives weight 4/3, which implements the extrapolation from 8 and 16 segments per edge.

The numerical check takes a view along +Z, identity UV-to-normal map, unit reflectance and nearly uniform filter. The projected area then equals one quarter of the rectangle's solid angle, about 0.030087381 for this lamp.

## Scope

The CPU example scans supplied faces directly. Use a rectangle wholly above the horizon and a regular, star-shaped corrected contour. Unsupported contours raise an error. The production renderer also has horizon fallbacks, angular indexing and GPU queue compaction.

[The one-thread shader](../src/area/example.hlsl) demonstrates **first-pass geometry**. Upload three FP32 records `(0,0,-0.3,-0.2)`, `(1,0,0.4,-0.2)`, `(0,1,-0.3,0.45)` to `t0` (16-byte stride), bind one writable float4 at `u0`, and dispatch (1,1,1). The expected mass, projected mean and success flag are approximately `(0.320214, -0.00001721, -0.00000854, 1)`. The calling renderer supplies resource binding and dispatch.
