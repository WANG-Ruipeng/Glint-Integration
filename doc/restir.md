# Integrating with ReSTIR

[NumPy reference](../src/restir/reuse.py) · [Procedural checks](../src/restir/check.py) · [HLSL helpers](../src/restir/reuse.hlsli)

Run `python src/restir/check.py` from the repository root. The example evaluates a scratched footprint, transports a panel ID, tests partial visibility and checks sky normalization. It exercises the estimator at a receiving pixel. A renderer supplies surface data, temporal reprojection, neighbor selection and shadow tests.

## Build a table of 16 panels (Sec. 5 and S3.1)

1. Work in the receiver's tangent frame. After facing and horizon checks, `possible` compares a projected half-vector disk with the normal boxes covering the footprint. Supply the bounding sphere of the entire array, including gaps. Keep the pixel if the bound is inconclusive.
2. Call `budget(active)` with the number of surviving pixels. A nonempty queue uses 2,048 to 32,768 samples per pixel. Use a common random 2D shift with `lattice_offsets(n, pass_index, shift)` for passes 0 through 3. Multiply each returned offset by the footprint half extents and add its center. Offsets beyond three standard deviations have already been discarded.
3. Interpolate the projected normal on each texture triangle. Reflect the view and evaluate [the optical response](area.md). Pass the directions and optical RGB weights to `panel_hits` with the original count `n`. For the square grid, the cross product of its two unit axes points toward the receiver. The function intersects the common plane, rejects gaps, quantizes the optical weights and multiplies each hit by its panel's radiance divided by `n`.
4. `hits.table()` returns RGB sums `B` and probabilities `q` proportional to the Euclidean lengths of those sums. The empty table uses a uniform distribution and returns black. With visibility already known to be one, `B.sum(axis=0)` is the full finite integral.

## Reuse the ID and test visibility

Store the source ID and the table that generated it together. Each source draws with `rng.choice(16, p=q)`. The paper uses unit targets and incoming weights for RTXDI source selection. The set of eligible sources may depend on geometry. Selection must remain independent of their sampled IDs. The paper uses basic bias correction, history limit 20, four axial neighbors, relative depth threshold 0.1 and normal cosine threshold 0.95.

Apply maximal coupling **once**, after spatial reuse. Given the selected source's panel ID `j` and probabilities `source_q`, and the receiver's local `hits`:

```python
from src.restir.reuse import receive

B, q = hits.table()
winner = receive(j, source_q, q, *rng.random(2))
open_rgb = B[winner] / q[winner]
visible_rgb = hits.visible(winner, test, rng, visits=4, grid=4)
```

These are two alternative estimates. Keep `(winner, q)` for future reuse. The probability of keeping ID `j` is the smaller of one and `q[j] / source_q[j]`. A rejected draw is replaced from the positive part of `q - source_q`. The resulting ID follows `q`, so its reciprocal appears only once in shading.

For a single visibility test, omit `visits` and `grid`. The callback `test(endpoint)` returns a boolean for a receiver-local endpoint. Each contributing hit competes with rate equal to its RGB channel sum. For several visits, the code chooses a uniform phase inside the winning panel's probability interval, then spaces the visits evenly around the unit interval. It orders panels and cells in Morton order and tests one hit per visited cell. Repeated visits share that result. The paper also uses 16 visits with an 8 × 8 grid. Conditional on the finite table this recovers the expected visible sum. A scratch missed by all footprint samples remains missing.

## Reuse the sky separately (Sec. 5 and S3.3)

Use `build_solar_cells(rgb, interpolate=True)` from [solar preparation](../src/solar/prepare.py) to interpolate the sky across the solar vertices. Integrate the residual [solar cells](solar.md) separately.

At each source, `sky_uv(shift)` produces 256 digitally shifted Sobol points. Map them through `sky_offsets` into the local footprint. Multiply the reflected **sky** radiance by the optical response and the retained Gaussian mass `MASS**2` (about 0.994608). Export one initial record with `sky_sample(uv, rgb, rng.random())`. Its score is luminance floored at 0.01 and its weight is the mean score divided by the selected score.

Call `sky_with_sun(local_rgb, imports, evaluate, sun_rgb)` with the receiver's 256 sky contributions and up to five initial records from four axial neighbors and the preceding pass. Accept in-bounds foreground sources with normal cosine at least 0.95. The callback `evaluate(uv)` remaps an imported unit-square point to this receiver and evaluates the same sky integrand. Each imported record counts once in the denominator. Add the integrated sun once after averaging.
