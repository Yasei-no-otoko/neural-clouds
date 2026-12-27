# Fast Clouds

A 30-second interactive WebGL 2 flight over a periodic cumulus field. The renderer estimates
the first light scattering event analytically and evaluates a 194-parameter neural network
for bounced sunlight and diffuse sky and sea light at each occupied sample. This is an independent reconstruction
of a public demonstration. The volume, camera paths, input features, network and color response
were developed for this project.

## Run

Run `node serve.mjs` from a checkout with the generated assets. The default port is 8836,
overridable with `PORT`. The server exposes `site/` and its linked demo assets, including
four plain-text links to the offline tools. It serves compressed 3D textures to browsers
with gzip support. The renderer needs WebGL 2 with a maximum 3D texture dimension of at
least 384. The explainer at `/process/` and reference viewer at `/compare/` work without WebGL.

- Scrub the timeline, or click the shot name to jump. The wipe runs from 11.15 to 13.8 s.
- `/?t=12.5&paused&compare` opens a fixed comparison.
- `/?t=20` starts the sunset. For four seconds the camera stays still as the sun
  drops from 46° to 11°. Scrub the timeline to move the shadows back and forth.
- `/?t=20&replay` loops the shot at half speed with the controls hidden. Tap or
  press Escape to resume the tour. Reduced motion keeps the usual paused view.
- Auto adjusts ray spacing and resolution around a 30 fps target. It remembers
  a separate budget for the sunset and can supersample up to 1.3× per axis
  on desktop. High uses finer steps and up to 1.6× per axis with a 9.44 MP cap.
- Drag to look around, scroll to zoom, and use **WASD** to move and **Q/E** to descend or climb.
- **Space** toggles playback, **C** compares passes, **R** resets the view, **H** hides
  controls and **F** toggles fullscreen.

## Rebuild

The working data lives behind an ignored `data` symlink. The linked `site/volumes`
directory contains only the runtime grids, diagnostic slice and WebP stills.
Source footage stays outside the site and never enters the training set.

1. Set up `data/` on suitable storage. Install a CUDA toolkit with nvcc, GNU Make,
   pigz and Python with NumPy and SciPy. Run `make bake` on an NVIDIA GPU. This creates
   the cloud, detail texture, two runtime light volumes, two more training light
   volumes, diagnostic slice and binary training data. Four sun directions each
   get 70,000 training points and 4,000 validation points with 2,048 paths per point.
   A 256-path control uses the same locations and views.
2. Run `make train TRAIN_PYTHON=/path/to/python` in a PyTorch and NumPy environment.
   The weights and validation metrics in `site/network.glsl` and
   `site/process/results.json` are already in version control. Training again is necessary
   when changing density, extinction, phase function, sun directions or input encodings.
3. Start the server and set `BASE_URL` to its address. Install the Playwright Node package
   and Chromium for the optional browser tools. `CHROME` can select an existing executable.
   The tools request hardware ANGLE with EGL on Linux.

```sh
node tools/browser.cjs "$BASE_URL" validate
node tools/browser.cjs "$BASE_URL" stills
node tools/browser.cjs "$BASE_URL" benchmark
```

The validation job uses WebGL transform feedback to compare the exported network's mean
absolute error to the PyTorch result over 16,000 held-out samples. The stills job renders
the flight thumbnails, matched comparison and sunset pair. The historical images `early.webp` and
`revised.webp` in the development notes are preserved separately with the runtime assets.
The benchmark needs EXT_disjoint_timer_query_webgl2 and writes a hardware-specific
measurement to `site/process/benchmark.json`. It compares the full neural and first-bounce
shaders in one fixed view, then measures three sweeps of 120 sun positions at 1080p and 4K.
Run `node --test tools/quality.test.mjs` to exercise the Auto controller without a browser.

## Reference frames

Run these after baking and training. The first command reuses the live camera matrices
and renders four views to linear floating-point light integrals under `data/reference/`.
The second uses the same WebGL shader as the flight for color, atmosphere, sea, sky,
bloom and display conversion. It requires FFmpeg with lossless WebP support and ExifTool.

```sh
node tools/reference.mjs
node tools/browser.cjs "$BASE_URL" compare
```

Each covered pixel samples four view rays, 16 first-collision depths per ray and
64 random walks per depth. The CUDA reference traces shadow rays at 6 m spacing at
every collision and caps each walk at 4,096 collisions. The code measures the change
when substituting all cloud terms or just indirect light. It retains separate sums
for half of the paths to estimate residual sampling noise. The comparison page uses
lossless WebP files and `site/process/comparison.json`. Scores are measured in
display levels, separately over R, G and B in pixels with at least 50% cloud opacity.
The floating point data and rendered assets remain in the ignored data directory.

## Implementation

- `tools/bake.py` and `tools/cloud.cu` build the periodic field, distance estimates,
  sun-depth textures, multiscale visibility features and Monte Carlo paths.
- `tools/train.py` trains a 12 → 8 → 8 → 2 MLP, folds standardization into the first
  layer and emits column-major GLSL constants.
- `site/sun.glsl` evaluates light transmission to the water surface and, during the
  sunset, through the 3D field. `site/blur.glsl` computes two spatial averages of
  transmission for the neural inputs. The other shots use baked 3D lighting.
- `site/cloud.glsl` marches rays, evaluates the two lighting terms, and reprojects the
  previous frame. `site/finish.glsl` resolves subpixel samples and spreads the brightest
  highlights. `site/renderer.js` compiles separate direct and neural variants.
- `site/flight.js` contains the shot paths. `site/app.js` handles navigation, scrubbing,
  input and the adaptive sampling budgets from `site/quality.js`. The browser has no runtime dependencies.

Related research includes [Deep Scattering](https://arxiv.org/abs/1709.05418) by
Kallweit et al. (2017). This project uses a smaller, scene-specific descriptor.
Inter is distributed under the SIL Open Font License in `site/assets/inter-license.txt`.
