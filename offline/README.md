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
