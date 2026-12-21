# Panel integration with ReSTIR

[NumPy reference](../src/restir/reuse.py) · [Checks](../src/restir/check.py) · [HLSL helpers](../src/restir/reuse.hlsli)

Run `python src/restir/check.py` from the repository root. The renderer supplies surface data, source selection and shadow queries. The examples implement receiver-side sampling in Sec. 5 and S3.1.

## One footprint for 16 panels

After facing and horizon tests, `possible` compares the disk of projected half-vectors with the normal boxes covering a pixel. Use the whole array's bounding sphere, including gaps. In the receiver frame the cross product of the two panel axes points toward the receiver.

* **Fixed visibility.** `budget(active)` allocates 2,048 to 32,768 directions per surviving pixel. `lattice_offsets` interleaves four shifted passes. Multiply offsets by the three-sigma half-widths and add the footprint center.
* **Moving blockers.** `shadow_samples` takes [texel triangles](area.md), the footprint center and half-widths, conservative projected-normal bounds and a random 2D shift. Use the disk from `normal_disk` to obtain bounds `(xy-r, xy+r)`. The optional UV box must enclose every possible hit. On the longer projected edge's texture axis, map each sampled chord onto the interval inside the bounds. Return the original count, remapped normals and weights. The weight includes the retained box probability, the chord length ratio and the new Gaussian response divided by the original proposal density.

Recompute reflection and [optical response](area.md) at each sampled normal. Multiply the optical RGB by the returned weight for blocked arrays. `panel_hits` intersects one plane, rejects gaps and divides by the original count. An empty footprint contributes zero.

## Reuse and visibility

Each source draws a panel from its local RGB table, with probability proportional to the Euclidean length of the panel sum. Keep the ID and table together. RTXDI picks a source independently of IDs using unit targets and incoming weights. Apply maximal coupling once after spatial reuse. Keep the source ID with probability `min(1, q[j]/source_q[j])` and draw from the positive part of `q-source_q` on rejection.

```python
from src.restir.reuse import receive

B, q = hits.table()
winner = receive(j, source_q, q, *rng.random(2))
rgb = hits.visible(winner, test, rng)
```

Store `(winner, q)` for reuse. For an unblocked array simply sum `B` over panels. Under occlusion, `test(endpoint)` evaluates visibility at a receiver-local hit.

By default we use up to 768 directions and four strata. White panels follow a Hilbert curve. Colored panels follow a short tour based on color and center separation. Starting with equal widths, move the outer cuts and then the inner cut to reduce within-stratum color differences. A uniform position in the winner's probability interval supplies a shared relative offset for all strata.

For **4K**, pass `adaptive=True` to both `shadow_samples` and `hits.visible`. The footprint width and retained probability select 32 to 1,024 directions. The total unoccluded RGB mass sets one to four strata. Each stratum contributes one position to each of two groups. Score complementary pairs by weighted color and spatial separation, then use the group containing the original draw.

For a panel with `n` visits and total stratum width `m`, take `n` equally spaced draws in Hilbert order with a fresh random shift. A hit with RGB contribution `c` has local probability `p` proportional to its channel sum. Each visible draw contributes `m*c/(n*q[j]*p)`. Only identical direction indices share a ray. This estimator recovers the visible sum in expectation for a fixed table. The original footprint quadrature can still miss a scratch.

The [shader example](../src/restir/check_reuse.hlsl) consumes the tour, unit emission colors, disk radius in panel pitches and Hilbert-ordered hits. It uses supplied hit visibility in place of a renderer's ray queries.

## Reuse the sky separately (Sec. 5 and S3.3)

Use `build_solar_cells(rgb, interpolate=True)` from [solar preparation](../src/solar/prepare.py) to interpolate the sky across the solar vertices. Integrate the residual [solar cells](solar.md) separately.

At each source, `sky_uv(shift)` produces 256 digitally shifted Sobol points. Map them through `sky_offsets` into the local footprint. Multiply the reflected **sky** radiance by the optical response and the retained Gaussian mass `MASS**2` (about 0.994608). Export one initial record with `sky_sample(uv, rgb, rng.random())`. Its score is luminance floored at 0.01 and its weight is the mean score divided by the selected score.

Call `sky_with_sun(local_rgb, imports, evaluate, sun_rgb)` with the receiver's 256 sky contributions and up to five initial records from four axial neighbors and the preceding pass. Accept in-bounds foreground sources with normal cosine at least 0.95. The callback `evaluate(uv)` remaps an imported unit-square point to this receiver and evaluates the same sky integrand. Each imported record counts once in the denominator. Add the integrated sun once after averaging.
