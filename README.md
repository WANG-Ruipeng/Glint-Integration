<h1 align="center">Glint Integration on Explicit Micro-Geometry</h1>

<p align="center">
  <a href="doc/paper/glints-paper-full.pdf"><strong>Paper and supplement</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="experiments/pixel.py">One pixel</a> &nbsp;·&nbsp;
  <a href="experiments/README.md">Reproduction guide</a>
</p>

![A scratched model car and a brushed wrench reflecting a rectangular lamp on a workbench](doc/images/workbench.png)

*A scratch narrower than a pixel can produce its brightest reflection.* We integrate direct illumination over the texture triangles covered by a pixel. The same footprint determines which parts of a lamp are visible in reflection, where to spend extra environment lookups and which light panel to sample.

## Quick start

Use Python 3.12 and NumPy. Run from the repository root.

```sh
python -m pip install -r src/requirements.txt
python src/check.py
```

The checks run offline on the CPU. They exercise the integrators on generated inputs and recompute selected paper results from the [included measurements](experiments/README.md). With DirectX Shader Compiler on your path, `python src/check.py --dxc dxc` also compiles the four shader examples.

**Start with [one pixel](experiments/pixel.py).** Run `python experiments/pixel.py` to shade a square lamp, then split it into 16 panels over the same microgeometry. The example compares the refined boundary integral, the sum of the panel contributions and four reused draws.

## From the paper to the code

| Paper | Method | Implementation |
|---|---|---|
| §3 | [Area lights](doc/area.md) | [Clip each triangle, integrate six corrected chords and refine close peaks](src/area/rectangle.py) |
| §4.1 | [Distributed HDR](doc/ibl.md) | [Use filtered luminance variance to refine eight of 128 normal clusters](src/ibl/environment.py) |
| §4.2 | [Solar highlights](doc/solar.md) | [Integrate 12 bilinear cells and shade the remaining sky](src/solar/integrate.py) |
| §5 | [ReSTIR](doc/restir.md) | [Sample a panel by RGB magnitude, transport its ID and test a local endpoint](src/restir/reuse.py) |

## Results

### Solar highlights

<p align="center">
  <img src="doc/images/kloofendal.png" width="768" alt="Two regions on the Stanford Bunny, each followed by its UV reference, the integrated result and magnified error">
  <br>
  <sub>Scene &nbsp; · &nbsp; UV reference &nbsp; · &nbsp; Ours &nbsp; · &nbsp; Absolute display error ×32</sub>
</p>

**Fig. 12.** The brightest patch and a textured reflection on the frame with the largest spatial error. Across 32 frames under Kloofendal, the method recovers **94.71%** of reference peaks and **99.10%** of strong peaks.

### Panel sampling

<p align="center">
  <img src="doc/images/kettle.png" width="900" alt="A kettle and three crops of the reflection below the spout, comparing RTXDI Point, panel integration and the reference">
  <br>
  <sub>Scene &nbsp; · &nbsp; RTXDI Point &nbsp; · &nbsp; Ours &nbsp; · &nbsp; Reference</sub>
</p>

**Fig. 13.** A single point often misses the scratch reflecting the lamp. On the first pass, median lamp RGB error over the entire metal mask falls from **149.06% to 0.912%**. Direct lighting takes **5.555 ms and 0.422 ms**, respectively, including support screening.

The pictures and timings come from the paper's D3D12 renderer on an RTX 5080. This package contains numerical references, HLSL examples and small measurement records. It omits the production renderer, RTXDI runtime and full scenes. [Scope, data and credits](experiments/README.md).
