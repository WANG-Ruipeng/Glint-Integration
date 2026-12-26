# Wu material for mixed footprint quadrature

This CPU build prepares the two buffers used by the [D3D12 shader](../ibl/mixed.hlsl). A camera or HDR change can reuse both files. From the repository root, after preparing the Wu assets, run

```powershell
python -B gpu/bake/run.py --assets external --work work/material --strict
```

The script reads `external/converted/normal`, a 1024 × 1024 array of pairs of little-endian FP32 projected normals. It checks the input hash and builds the C++ tools with MSVC x64. Allow about 1 GiB of scratch disk space. Each run rebuilds the material from the input and removes its temporary files.

## What the build computes

1. Assign inverse-warped bin centers to the [128 Wu prototypes](../../src/ibl/prototypes.csv). [field.cpp](field.cpp) integrates eight subtriangle centroids per texel and accumulates the mean, covariance and spatial moments of each cluster.
2. [run.py](run.py) filters those moments on periodic Gaussian grids. Pitch 64 participates in normalization. The 19 runtime grids use pitches 2 through 32 in each dimension, with pitch product at least 32.
3. [encode.cpp](encode.cpp) learns one 256-entry codebook and performs three in-place passes of neighbor error feedback. The resulting grid has 263,168 nodes of 128 bytes each.
4. The fixed Wu partition also supplies [eight subclusters per parent](subclusters.csv), in prototype order. The six columns hold the two mean offsets, mass and three covariance entries. For each parent the build evaluates all 266 partitions into six groups, restores the merged scatter and updates the tilt coefficients. These constants are specific to the Wu material.

## Outputs

| File | Bytes before allocation alignment | Layout |
|---|---:|---|
| `material.bin` | 33,721,856 | 2,560 bytes of headers, 33,685,504 bytes of interleaved spatial codes, 1,024 bytes of codebook, 32,768 bytes of angular parameters |
| `normal.bin` | 4,194,304 | 8 × 8 tiles with two 15-bit components and two triangle flags per texel |

The script prints SHA-256 fingerprints. The Wu row of Table S1 matched on Windows x64 with Python 3.14.2, NumPy 2.5.1 and MSVC 14.42. The script sets OpenBLAS to 24 threads before importing NumPy. Other BLAS builds and CPU kernels can change FP32 rounding during projection. With `--strict`, any fingerprint mismatch stops the build before publishing the files. Without it, a different atlas fingerprint produces a warning. The input and tiled normal hashes must always match.
