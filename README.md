# Fast Clouds

A 30-second interactive WebGL 2 flight over a periodic cumulus field. The renderer estimates
the first light scattering event analytically and evaluates a 153-parameter neural network
for the indirect contribution at each occupied sample. This is an independent reconstruction
of a public demonstration. The volume, camera paths, input features, network and color response
were developed for this project.

## Run

Run `node serve.mjs` from a checkout with the generated assets. The default port is 8836,
overridable with `PORT`. The server exposes `site/` and its linked demo assets, including
three plain-text links to the offline tools. It serves compressed 3D textures to browsers
with gzip support. The renderer needs WebGL 2 with a maximum 3D texture dimension of at
least 384. The explainer at `/process/` works without WebGL.

- Scrub the timeline, or click the shot name to jump. The wipe runs from 11.15 to 13.8 s.
- `/?t=12.5&paused&compare` opens a fixed comparison.
- Drag to look around, scroll to zoom, and use **WASD** to move and **Q/E** to descend or climb.
- **Space** toggles playback, **C** compares passes, **R** resets the view, **H** hides
  controls and **F** toggles fullscreen.

## Rebuild

The working data lives behind an ignored `data` symlink. The linked `site/volumes`
directory contains only the runtime grids, diagnostic slice and WebP stills.
Source footage stays outside the site and never enters the training set.

1. Set up `data/` on suitable storage. Install a CUDA toolkit with nvcc, GNU Make,
   pigz and Python with NumPy and SciPy. Run `make bake` on an NVIDIA GPU. This creates
   the cloud, detail texture, two light volumes, slice and binary training data.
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
the flight thumbnails and the matched comparison. The historical images `early.webp` and
`revised.webp` in the development notes are preserved separately with the runtime assets.
The benchmark needs EXT_disjoint_timer_query_webgl2 and writes a hardware-specific
measurement to `site/process/benchmark.json`.

## Implementation

- `tools/bake.py` and `tools/cloud.cu` build the periodic field, distance estimates,
  sun-depth textures, multiscale visibility features and Monte Carlo paths.
- `tools/train.py` trains an 8 → 8 → 8 → 1 MLP, folds standardization into the first
  layer and emits column-major GLSL constants.
- `site/cloud.glsl` marches rays, evaluates the two lighting terms, and reprojects the
  previous frame. `site/renderer.js` compiles separate direct and neural variants.
- `site/flight.js` contains the shot paths. `site/app.js` handles navigation, scrubbing,
  input and resolution scaling. The browser has no runtime dependencies.

Related research includes [Deep Scattering](https://arxiv.org/abs/1709.05418) by
Kallweit et al. (2017). This project uses a smaller, scene-specific descriptor.
Inter is distributed under the SIL Open Font License in `site/assets/inter-license.txt`.
