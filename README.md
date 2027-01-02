# Neural Clouds

## CUDA-free GPU computing with native Vulkan

**This fork runs the offline cloud generation, Monte Carlo path tracing and neural multiple-scattering training on Vulkan — without an NVIDIA GPU, CUDA toolkit, or HIP/ROCm runtime in the native C++/GLSL backend.** Browser playback uses WebGL 2.

- **Native Vulkan:** [AMD Radeon port and build instructions](https://github.com/Yasei-no-otoko/neural-clouds/tree/rocm-radeon-8060s), including density/detail/depth grids, path tracing, and a 194-parameter neural network trainer. The native executable uses the Vulkan loader; the surrounding data preparation can use Python.
- **Custom cloud training:** [source and reproducible benchmark](https://github.com/Yasei-no-otoko/neural-clouds/tree/original-cloud-training) · [custom cloud guide](https://github.com/Yasei-no-otoko/neural-clouds/blob/original-cloud-training/offline/README_CUSTOM_CLOUD.md). Generate your own cloud shape, trace Monte Carlo training targets, train and export the learned network using Vulkan.
- **Optional alternatives:** HIP/ROCm is a separate reference and comparison backend; the original NVIDIA CUDA implementation remains available for upstream compatibility. Neither is required by the native Vulkan backend.

### Measured on an AMD Radeon 8060S integrated GPU

Ryzen AI Max+ 395 / MS-S1 Max, Windows, Vulkan API 1.4.367. Same 194-parameter network, 28,672 training points, 4,096 held-out points, 120 epochs (1,680 updates), initial weights and sample order. Synchronized training wall-clock medians from three actual runs per backend:

| Backend | Training time | Held-out two-channel MAE |
| --- | ---: | ---: |
| **Native Vulkan (C++/GLSL)** | **0.789 s** | **0.113437** |
| Optional HIP / ROCm PyTorch reference | 3.359 s | 0.114975 |

**4.26× faster synchronized training** than the optional HIP/PyTorch implementation on this workload. Full Monte Carlo teacher-data generation took **107.692 s separately** (67.1 million paths, starting with the previously baked density). These measurements are not an NVIDIA/CUDA speed comparison or the upstream full training workload; see the [measurement details and caveats](https://github.com/Yasei-no-otoko/neural-clouds/blob/original-cloud-training/offline/README_CUSTOM_CLOUD.md#measured-original-cloud-workload-radeon-8060s-windows).

This public fork provides the generic implementation; the custom cloud scene, generated data, learned weights and demo video remain private. Upstream [Neural Clouds](https://github.com/kylemcdonald/neural-clouds), MIT license, and credits are retained.

---

## Original upstream README

The following documentation describes the original project by Kyle McDonald, including the upstream demo, release assets and CUDA workflow.

**[Fly through the clouds](https://kylemcdonald.github.io/neural-clouds/)** · [How it works](https://kylemcdonald.github.io/neural-clouds/process/) · [Compare with path tracing](https://kylemcdonald.github.io/neural-clouds/compare/)

Fly through cumulus clouds in WebGL 2 and see how a **194-parameter neural
network** lights the shadows. The shader computes the first bounce of sunlight
directly. The network estimates the light scattered by subsequent bounces at
each sample along the camera ray. I trained it on Monte Carlo paths through
this particular cloud field.

The 30-second flight starts with a low sun reflecting off the ocean. At
10 seconds the camera cuts to direct lighting. A white line then sweeps across
the scene to reveal multiple scattering. At 20 seconds the camera holds still
as the setting sun casts long shadows across the ocean. The demo includes an
illustrated walkthrough and four comparisons with offline path traces.

## Run the demo

**[Download the runnable demo](https://github.com/kylemcdonald/neural-clouds/releases/latest/download/neural-clouds.zip)**
and unzip it. This bundle includes the source, trained network, six binary
grids and all 25 images. With Node.js 20 or newer, open the `neural-clouds`
directory and run the server.

```sh
node serve.mjs
```

Open the root page on port `8836` in your browser. The server listens on all
IPv4 interfaces. Set `PORT` to change the port. Playback uses
only the bundled files and requires WebGL 2 with a maximum 3D texture dimension
of at least 384. The two companion pages also work without WebGL.

**Starting from a Git checkout?** The Git repository and GitHub’s automatic
source archives omit the generated volumes. Download the
[runtime assets](https://github.com/kylemcdonald/neural-clouds/releases/latest/download/neural-clouds-assets.zip)
into the project directory, then run the following commands.

```sh
unzip neural-clouds-assets.zip -d data
node serve.mjs
```

To generate the grids on an NVIDIA GPU, see the [offline build guide](offline/README.md).
CUDA, Python and npm packages are optional for playback.

## Explore

| Path | View |
| --- | --- |
| `/` | The six-shot, 30-second flight |
| `/?t=12.5&paused&compare` | Drag the boundary between direct and neural lighting |
| `/?t=20&replay` | Loop the sunset at half speed with the controls hidden |
| `/process/` | Explore a cloud cross section, the training process and GPU timings |
| `/process/#edges` | Slide between the earlier and revised cloud silhouettes under identical lighting |
| `/compare/` | Compare four matched views against offline path traces and inspect the error maps |

On a touchscreen, drag with **one finger** to look around and **two fingers**
to pan. Spread two fingers to fly forward or pinch them together to fly
backward. The camera moves through the volume at a fixed field of view.
Touching and dragging pauses the flight. Tap **Reset view** to return to the
camera path and **Play** to resume.

Scrub the timeline or click the shot name to jump. Drag to look around, scroll
to zoom and use **WASD** to fly. **Q** and **E** move down and up. **Space**
toggles playback, **C** compares lighting, **R** resets the camera, **H** hides
controls and **F** toggles fullscreen.

Auto adjusts the render resolution and ray spacing toward 30 fps. High uses a
finer step and up to 1.6× supersampling per axis, capped at 9.44 million pixels.
The moving sunset has a separate Auto budget.

## Render the portrait tour

Install the browser tools and FFmpeg with libx264. The renderer uses Chromium
with WebGL 2. Set `CHROME` to an existing browser executable to use it instead
of downloading Chromium.

```sh
npm ci
npx playwright install chromium
npm run tour
```

The command starts its own temporary server and writes
`data/exports/neural-clouds-2160x3840-60.mp4`. It renders 1,800 distinct frames
at exact 1/60-second intervals with 24 samples per frame. The silent H.264
video uses the portrait camera path. A six-pixel white line moves from right
to left during the lighting wipe (11.15–13.80 seconds). Controls and labels
are hidden throughout.

Use `npm run tour -- --opening` to render only the first five seconds to
`data/exports/neural-clouds-first-light-2160x3840-60.mp4`. This leaves the
full-length export in place.

## Source map

| Directory | Contents |
| --- | --- |
| [site](site/) | Camera paths, controls, adaptive quality and the WebGL renderer |
| [site/shaders](site/shaders/) | Ray marching, trained weights, sun visibility, spatial filters and final color |
| [site/process](site/process/) and [site/compare](site/compare/) | Interactive notes, measurements and path-trace comparison |
| [offline](offline/) | Procedural volume generation, CUDA path tracing and PyTorch training |
| [tools](tools/) | HTTP serving, browser automation, video export and release packaging |
| [test](test/) | Camera, quality, server and browser checks |

The server maps `/volumes/` to selected files under `data/volumes/` and exposes
four offline source listings as plain text. The lists live in
[tools/assets.mjs](tools/assets.mjs). The `data/` directory can be a symlink.

## Test and package

- `npm test` runs the unit tests with Node alone.
- `npm run smoke` uses Playwright and the runtime assets to check the live flight,
  touch gestures, article links, images and all four comparisons.
- `npm run release` packages the tracked project files and runtime assets into
  both ZIPs in `data/exports/`. Run it in a Git checkout with `zip`, `unzip` and
  ExifTool installed. It checks volume sizes, removes location metadata from
  staged images and tests the archives. Both bundles exclude video exports.
- `npm run pages` stages the static site in a new directory under `data/` and
  prints its path. Run this in a Git checkout with the runtime assets installed.
  The [Pages workflow](.github/workflows/pages.yml) deploys this directory on
  pushes to `main` and manual runs from that branch. When replacing the
  grids, update the asset release tag and SHA-256 checksum in the workflow.

## Credits and license

This is an independent reconstruction of a publicly described technique.
The geometry, camera paths, training data and learned weights were created
for this project. Related research includes
[Deep Scattering](https://arxiv.org/abs/1709.05418) by Kallweit et al. (2017).

Neural Clouds is released under the [MIT License](LICENSE). The bundled Inter font
retains its [SIL Open Font License 1.1](site/assets/inter-license.txt).
