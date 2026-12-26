<h1 align="center">Glint Integration on Explicit Micro-Geometry</h1>

<p align="center">
  <a href="doc/paper/glints-paper-full.pdf"><strong>Paper and supplement</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="gpu/README.md">GPU rendering</a> &nbsp;·&nbsp;
  <a href="experiments/pixel.py">One pixel</a> &nbsp;·&nbsp;
  <a href="experiments/README.md">Reproduction guide</a>
</p>

![A brushed lampshade and scratched wrench with crops comparing RTXDI Point, Wu et al. and our integrator](doc/images/fig01-lamp-wrench.png)

[**Fig. 1**](doc/paper/glints-paper-full.pdf#page=1) · At matched shading time, our GPU integrator preserves streaks that break into speckles with the CPU sampler of Wu et al. The gold brackets mark 128 × 128 crops. Times cover metal shading over the full 4K image. [Measurements and scene credits](experiments/README.md#fig-1).

*A scratch narrower than a pixel can produce its brightest reflection.* We integrate direct illumination over the texture triangles covered by a pixel. The same footprint determines which parts of a lamp appear in reflection, where to refine the sky and where to test shadows.

## Quick start

Use Python 3.12 and NumPy. Run from the repository root.

```sh
python -m pip install -r src/requirements.txt
python src/check.py
```

The checks run offline on the CPU. They exercise the integrators on generated inputs and recompute selected paper results from the [included measurements](experiments/README.md). With DirectX Shader Compiler on your path, `python src/check.py --dxc dxc` also compiles the four shader examples.

**Start with [one pixel](experiments/pixel.py).** Run `python experiments/pixel.py` to shade a square lamp, then split it into 16 panels over the same microgeometry. The example compares the boundary integral with the panel sum, then adds a strip blocker and compares four visibility strata with testing every hit.

### Render on the GPU

On Windows with an NVIDIA GPU, [set up the D3D12 tools](gpu/README.md#quick-start) and run the four experiments from the repository root.

```powershell
python gpu/reproduce.py smoke --fetch
```

This builds the shaders and renders [the Wu square light](gpu/area/README.md), [Bunny under Room](gpu/ibl/README.md), [the teapot under sixteen panels](gpu/panels/README.md) and [solar highlights on Bunny](gpu/solar/README.md). Look in `work/gpu/` for the previews, measurements and fingerprint checks. Once the inputs are present, omit `--fetch` to run offline.

## From the paper to the code

![A lamp in 3D, its projection into normal space and the lit region of one UV triangle](doc/images/fig02-reflection.png)

[**Fig. 2**](doc/paper/glints-paper-full.pdf#page=2) · We project the lamp boundary into normal space, then map it back to each texture triangle. The teal region on the right is the part of the pixel footprint that reflects the lamp.

| Paper | Method | Implementation |
|---|---|---|
| §3 | [Area lights](doc/area.md) | [Clip each triangle, integrate six corrected chords and refine close peaks](src/area/rectangle.py) |
| §4 | [HDR environments](doc/ibl.md) | [Blend direct samples with an RGB-guided atlas](src/ibl/environment.py) and [integrate compact solar cores](doc/solar.md) |
| §5 | [ReSTIR](doc/restir.md) | [Reuse panel IDs by maximal coupling and stratify the receiver's visibility tests](src/restir/reuse.py) |

## Results

### Area lights

![Scratch detail and signed error for a weighted box, 16 angular strips and six corrected chords](doc/images/fig06-support.png)

[**Fig. 6**](doc/paper/glints-paper-full.pdf#page=6) · On frame 0 of the doubled square light test, six corrected chords recover **213 of 213 peaks** in the 104 × 104 crop, with **0.0161%** relative error. The weighted box recovers 169 peaks and 16 angular strips recover 207.

### Solar highlights

![Stanford Bunny under Kloofendal with two crops comparing 32 directions, 12 solar cells and a UV reference, followed by error maps](doc/images/fig18-solar.png)

[**Fig. 18**](doc/paper/glints-paper-full.pdf#page=9) · With sky reuse fixed, replacing 32 sampled directions with 12 solar cells reduces relative RGB error on the sunlit scratch (A) from **1.217% to 0.172%**. In the sky-only crop (B), both methods give **1.513%**. Each crop covers 64 × 64 pixels on frame 23 after four passes.

### Panel sampling

<p align="center">
  <img src="doc/images/fig16-panels.png" width="900" alt="Helmet, teapot and camera rail with detail crops comparing RTXDI Point, panel integration and the reference">
  <br>
  <sub>Scene &nbsp; · &nbsp; RTXDI Point &nbsp; · &nbsp; Panel &nbsp; · &nbsp; Reference</sub>
</p>

[**Fig. 16**](doc/paper/glints-paper-full.pdf#page=9) · The boxes mark 64 × 64 details on the helmet, teapot and camera rail after **four passes** with visibility fixed. On the helmet, panel integration reduces median relative RGB error over the full metal mask from **153.36% to 0.172%** compared with RTXDI Point (Fig. 15a).

**Fig. 15(b).** With moving blockers at 4K, adaptive sampling uses one to four strata. Across 23 settings with matched scheduling, mean direct-light time falls from **36.11 to 21.69 ms** and relative RGB error from **15.71% to 13.21%**.

The paper reports D3D12 measurements on an RTX 5080 and a CPU baseline from Wu et al. The [GPU experiments](gpu/README.md) rebuild four representative views from source. The [offline examples](experiments/README.md) cover the numerical methods and selected archived measurements, including the Fig. 1 timings. The full 4K showcase scenes are outside this package.
