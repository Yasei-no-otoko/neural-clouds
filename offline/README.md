# Rebuilding the cloud field

Run commands from the project root. The demo ships with trained weights in
[network.glsl](../site/shaders/network.glsl). Rebuilding just the textures
lets you fly through the scene without running the training job.

## Runtime grids

Use an NVIDIA GPU, a CUDA toolkit with `nvcc`, a C++17 host compiler, GNU Make
and Python with NumPy and SciPy. The default CUDA architecture is `native`.
Override it with `CUDA_ARCH` if needed.

```sh
python3 -m pip install -r offline/requirements.txt
make volumes
```

[bake.py](bake.py) places overlapping ellipsoids in a periodic field.
[cloud.cu](cloud.cu) erodes the surfaces and integrates sun depth. The Python
pass attenuates sparse fragments using a 64 m Gaussian filter before computing
a signed distance estimate, local shape features and visibility at two
spatial scales. [slice.py](slice.py) extracts the vertical section
used by the explainer.

| File in `data/volumes/` | Shape | Encoding |
| --- | --- | --- |
| `cloud.bin` | 384 × 128 × 384 | Coarse density, R8 |
| `detail.bin` | 96 × 96 × 96 | Repeating erosion texture, R8 |
| `probes0.bin`, `probes1.bin` | 192 × 64 × 192 each | Distance, sun depth and two visibility averages, RGBA8 |
| `shape.bin` | 192 × 64 × 192 | Local slope and cloud cover, RGBA8 |
| `slice.bin` | 800 × 400 | Eroded density and sun depth, RG8 |

The textures are sufficient for the WebGL renderer. The thumbnails, historical
images and reference frames are also needed for the complete site. The assets
ZIP includes them. The historical illustrations `early.webp`, `revised.webp`
and `edge-old.webp` come from earlier versions of the field.

## Training and validation

Install PyTorch in the training environment. Set `PYTHON` or `TRAIN_PYTHON`
when invoking Make to select different interpreters.

```sh
make bake
make train
```

The full bake includes the runtime grids. For each of four sun directions,
it traces 2,048 paths at 70,000 training and 4,000 held-out points. It also
traces a 256-path control at the same locations and view directions.
The images and reference footage play no role in training.

[train.py](train.py) compares four configurations, folds normalization into
the first layer of the 12 → 8 → 8 → 2 model and writes GLSL constants and
[validation metrics](../site/process/results.json). Retrain after changing
the field, scattering model or input features. GPU reductions can introduce
small differences between runs.

For the browser jobs, install Playwright as described in the
[main README](../README.md), run `node serve.mjs` and set `BASE_URL` to
the server's origin in another shell.

```sh
node tools/browser.mjs "$BASE_URL" validate
node tools/browser.mjs "$BASE_URL" stills
node tools/browser.mjs "$BASE_URL" benchmark
```

Validation runs the exported GLSL on all 16,000 held-out records using WebGL
transform feedback. The stills command renders the tour thumbnails, the
two lighting passes, a first-bounce close-up of the current cloud edge and
the high and low sun views. The benchmark requires
`EXT_disjoint_timer_query_webgl2`. It replaces
[benchmark.json](../site/process/benchmark.json) with timings from your
hardware. The fixed view compares the two lighting passes. The sunset test
runs three sweeps of 120 sun positions each at 1080p and 4K.

## Reference images

Start with the runtime grids, then run the following with the same server.
The second command requires FFmpeg with a lossless WebP encoder and ExifTool.

```sh
make reference
node tools/browser.mjs "$BASE_URL" compare
```

[reference.mjs](reference.mjs) passes the live camera matrices to the CUDA
[reference tracer](reference.cuh). Each covered pixel samples four view rays,
16 first-collision depths per ray and 64 random walks per depth. Shadow rays
use 6 m steps and walks stop after at most 4,096 collisions. The tracer saves
floating-point light integrals under `data/reference/` and separate sums for
half of the walks to estimate residual noise.

The browser uses the same sky, sea, haze, bloom and display conversion for
every variant. It replaces either the entire cloud lighting calculation or
only indirect light with the path-traced result. It writes the lossless WebP
pairs and [comparison metrics](../site/process/comparison.json). Errors use
display-channel values in pixels with at least 50% cloud opacity.

## AMD Radeon HIP backend (experimental)

This fork retains the NVIDIA CUDA backend and ports the offline volume
generator, depth integration, training-point and reference path-tracing
kernels to HIP. The browser renderer and trained weights remain WebGL 2.
The upstream project is an independent, compact procedural-cloud
implementation inspired by Kallweit et al.'s
[Deep Scattering](https://arxiv.org/abs/1709.05418), not a reproduction of
the original paper's training data or larger network. The upstream MIT
license and bundled Inter font's SIL OFL terms remain unchanged.

### Build on Windows (ROCm 10.4 / gfx1151)

Use the matching TheRock Windows HIP compiler/runtime wheels already
installed for Python 3.13; no CUDA toolkit or system driver changes are
required. The build script hard-links matching SDK DLLs into the ignored
output directory so the executable does not accidentally load an older
system HIP runtime.

```powershell
powershell -ExecutionPolicy Bypass -File offline/build-hip.ps1
$env:NEURAL_CLOUDS_GENERATOR = (Resolve-Path data/bin/cloud-hip.exe).Path
# Execute only when the GPU is idle.
& $env:NEURAL_CLOUDS_GENERATOR device-info
& $env:NEURAL_CLOUDS_GENERATOR self-test
$env:NC_TEXTURE_MODE = "software"
& $env:NEURAL_CLOUDS_GENERATOR self-test
Remove-Item Env:NC_TEXTURE_MODE
```

Linux HIP SDK: `make hip HIP_ARCH=gfx1151`, then set
`NEURAL_CLOUDS_GENERATOR=data/bin/cloud-hip` when invoking the Python or
Node workflows below. CUDA remains the default `make volumes` path.

The test checks normalized 3D R8, RGBA8 and R32F interpolation, wrap/clamp,
32-lane shuffle reductions, synthetic volume/depth/point kernels, and a
small path-traced reference. The Windows gfx1151 executable and both auto/software modes passed
all production-kernel smoke checks on a physical Radeon 8060S.
The selected HIP runtime reported wave32 and version 71926504.
The device did not expose native HIP image sampling, so auto selected
the software path. No native-texture parity is claimed.

The port fixes texture sampling conventions and explicit 32-lane shuffle
width. On HIP, `NC_TEXTURE_MODE=auto` uses native texture sampling if
supported, otherwise linear-memory trilinear interpolation; use
`native` or `software` for diagnostics. The fallback may differ slightly
from hardware fixed-point interpolation. HIP dispatches long kernels in
bounded, synchronised chunks to reduce Windows WDDM timeout risk.
Advanced users may override positive chunk sizes with
`NC_DENSITY_CHUNK`, `NC_DETAIL_CHUNK`, `NC_DEPTH_CHUNK`,
`NC_POINTS_CHUNK`, `NC_TRACE_CHUNK`, `NC_CONTROL_CHUNK`,
`NC_PRIMARY_CHUNK` and `NC_RENDER_CHUNK` within their workload limits.

After both texture modes pass, use the existing official runtime assets
if available, or execute `python offline/bake.py --volumes-only` and
`python offline/slice.py` (approximately 49 MB runtime volume output).
For a small camera/reference check, run `node offline/reference.mjs 8 1 14`; the default
1152-pixel reference and full training bake are expensive, not smoke tests.
Generated volumes, training records, reference images, DLLs, and binaries
are ignored, not committed.

### Radeon 8060S validation (Windows)

Physical MS-S1 Max, Ryzen AI Max+ 395 with Radeon 8060S (gfx1151).
TheRock ROCm 10.4, HIP 7.19.26504, torch
2.17.0a0+rocm10.4.0a20261220. Device idle before the run. The official
release ZIP is `neural-clouds-assets.zip` from
[v1.0.0](https://github.com/kylemcdonald/neural-clouds/releases/tag/v1.0.0)
with SHA256 `71e68c33b73967114b491f206474a4dbcbafdca664561449b81a7ec135cdeefe`.
It was downloaded solely for comparison; no release assets are rehosted.

The full-resolution regenerated runtime grids were compared byte-wise to
the original release; no image-based quality equivalence is claimed.
All six files differed by **at most one 8-bit code value**.

| Grid | Bytes | Exact bytes (%) | Mean absolute byte error |
| --- | ---: | ---: | ---: |
| cloud | 18,874,368 | 99.99615 | 0.00003852 |
| detail | 884,736 | 99.99322 | 0.00006782 |
| probes0 | 9,437,184 | 99.93069 | 0.00069311 |
| probes1 | 9,437,184 | 99.96620 | 0.00033802 |
| shape | 9,437,184 | 99.99675 | 0.00003253 |
| slice | 640,000 | 99.91484 | 0.00085156 |

Synchronized HIP dispatch wall time (includes per-chunk synchronization,
excludes CPU/SciPy processing, input loading and file I/O):

| Stage | Items | Seconds |
| --- | ---: | ---: |
| density | 18,874,368 | 0.589567 |
| detail | 884,736 | 0.003210 |
| depth (sun 0) | 18,874,368 | 1.552743 |
| depth (sun 1) | 18,874,368 | 3.988963 |
| trace 2048 paths (sun 0, sample) | 1,024 | 2.779706 |
| trace 2048 paths (sun 1, sample) | 1,024 | 2.837235 |
| control 256 paths (sun 0, sample) | 1,024 | 0.706579 |
| control 256 paths (sun 1, sample) | 1,024 | 0.693099 |

The 8 × 5 official-asset reference at shot time 14, 2,048 paths/pixel,
produced finite floating-point integrals for all 40 pixels (17 had
alpha > 0.5), 3.001 seconds including launch/readback. A 32 × 18
reference of the regenerated HIP volumes produced finite integrals for
all 576 pixels (260 had alpha > 0.5) in 27.991 seconds end-to-end.
The training smoke uses the same original 12→8→8→2 topology (194
parameters) on 2,048 regenerated training records (1,638 training and
410 held out). All features matched the 256-path control samples
exactly. After 40 epochs, two-channel mean absolute held-out error
decreased from 0.628855 to 0.165939. It leaves the released weights
unchanged and is not the upstream 296,000-point 4-sun validation.

```powershell
$env:NEURAL_CLOUDS_GENERATOR = (Resolve-Path data/bin/cloud-hip.exe).Path
python offline/bake.py --volumes-only
python offline/slice.py
foreach ($sun in 0,1) {
    & $env:NEURAL_CLOUDS_GENERATOR depth $sun
    & $env:NEURAL_CLOUDS_GENERATOR trace-sample $sun 1024
    & $env:NEURAL_CLOUDS_GENERATOR control-sample $sun 1024
}
python offline/hip-smoke.py
node offline/reference.mjs 32 1 14
```

The sample modes preserve production paths per point and write distinct
ignored sample files. This report does not compare speed against NVIDIA
hardware: no same-condition CUDA timing was executed.
