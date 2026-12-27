# Fast Clouds

Fly through a field of cumulus clouds in WebGL 2. The flight opens with a slow
pan past a backlit cloud. At five seconds the camera enters a corridor between
two cloud banks. At ten seconds the tour shows what sunlight looks like after
a single bounce. A wipe reveals how much light a
194-parameter neural network adds to the shadows. At twenty seconds, the camera
holds still while the sun sets and the cloud shadows cross the water.

The model estimates multiple scattering at points along each camera ray. It was
trained on Monte Carlo paths in this particular cloud field. The cloud shapes
stay fixed as the camera and light move.

## Run the demo

Use Node.js 20 or newer. The **fast-clouds.zip** release includes the source,
trained network, six binary grids and all 25 images. Unzip it, open the
`fast-clouds` directory and run the server.

```sh
node serve.mjs
```

Open the root page on port `8836` in your browser. The server listens on all
IPv4 interfaces. Set `PORT` to change the port. Playback uses
only the bundled files and requires WebGL 2 with a maximum 3D texture dimension
of at least 384. The two companion pages also work without WebGL.

**Starting from a Git checkout?** Extract **fast-clouds-assets.zip** into
`data/` before starting the server. The resulting path for the main grid
should be `data/volumes/cloud.bin`.

```sh
unzip fast-clouds-assets.zip -d data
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
`data/exports/fast-clouds-2160x3840-60.mp4`. It renders 1,800 distinct frames
at exact 1/60-second intervals with 24 samples per frame. The silent H.264
video uses the portrait camera path. A six-pixel white line moves from right
to left during the lighting wipe (11.15–13.80 seconds). Controls and labels
are hidden throughout.

Use `npm run tour -- --opening` to render only the first five seconds to
`data/exports/fast-clouds-first-light-2160x3840-60.mp4`. This leaves the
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
  article links, images and all four comparisons.
- `npm run release` packages the tracked project files and runtime assets into
  both ZIPs in `data/exports/`. Run it in a Git checkout with `zip`, `unzip` and
  ExifTool installed. It checks volume sizes, removes location metadata from
  staged images and tests the archives. The movie is a separate download.

## Credits and license

This is an independent reconstruction of a publicly described technique.
The geometry, camera paths, training data and learned weights were created
for this project. Related research includes
[Deep Scattering](https://arxiv.org/abs/1709.05418) by Kallweit et al. (2017).

Fast Clouds is released under the [MIT License](LICENSE). The bundled Inter font
retains its [SIL Open Font License 1.1](site/assets/inter-license.txt).
