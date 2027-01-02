# Custom cloud training and rendering — Vulkan / HIP

This optional extension keeps the upstream MIT code and original assets unchanged. The generated custom shape, teacher records, weights, shader, and video are local ignored data. No external distribution of these assets.

## Reproduce with your own shape

1. Use a float32 binary array of positive-radius ellipsoids (x,y,z,rx,ry,rz; metres within the 12288 x 4096 x 12288 periodic field).
2. Build the Vulkan backend (Windows Visual Studio C++, Vulkan SDK 1.4.370.0), then set NEURAL_CLOUDS_GENERATOR to the absolute path of the built executable. Do not execute the GPU steps concurrently with other GPU work.
3. `python offline/bake.py --puffs <user-puffs.bin> --sun 0 --trace-points 1024 --skip-control` is a pilot. Validate finite records; the actual trace path count remains 2048 per record. `--reuse-density --trace-points 8192 --skip-control` reuses the already support-filtered density (not filtering it twice) and generates all four sun directions.
4. `python offline/train_custom.py prepare --points 8192 --epochs 120 --batch 2048` writes one normalized float32 workload, common initialization, and identical per-epoch permutations for both backends. Each sun uses 7/8 train and 1/8 held-out; only training statistics normalize the inputs.
5. Explicit exclusive GPU permission: NC_GPU_EXCLUSIVE=YES. `python offline/train_custom.py vulkan --rep 3` and run `python offline/train_custom.py hip --rep 3` in the installed ROCm PyTorch environment (no CPU fallback). Both use the same 12-8-8-2 network, weighted squared error on sqrt targets, AdamW, LR 0.008 with reductions at epochs 70/98/112, batch order and seeds. The native path batches gradient and optimizer into one command buffer with compute barriers, GPU timestamps, and one synchronization per update.
6. `python offline/train_custom.py export --weights data/original/vulkan-0.bin` folds normalization into first layer, writes local GLSL and SHA provenance. The CPU oracle `python offline/test_train_custom.py` checks independent split/permutation/export normalization correctness before training.
7. Create local data/original/shape-meta.json with center=[x,y,z] (metres) for camera targeting. `npm ci` and local browser with hardware WebGL2; set CHROME to an existing browser executable. `node tools/custom-tour.mjs preview` renders eight independent 360-degree view samples, daytime and direct-only comparison. `node tools/custom-tour.mjs final 1920 6` streams raw rendered pixels into FFmpeg without disk frame dumping. The server binds only loopback and verifies the custom network hash before serving the learned shader. A local finish.glsl may optionally provide display grading. Browser contexts are bounded to 90 frames to avoid long-running resource accumulation.

## Measured original cloud workload (Radeon 8060S, Windows)

MS-S1 Max Ryzen AI Max+395, Adrenalin driver32.0.32031.5009, Vulkan API 1.4.367/SDK1.4.370.0, PyTorch2.17.0a0+rocm10.4.0a20261220 (HIP7.19.26504). New user-local cloud volume; 18,874,368 density voxels (3.5414% nonzero), 884,736 detail voxels. 542 custom ellipsoids. Training data 32,768 points, four sun directions, 67,108,864 Monte Carlo paths total; 28,672 train, 4,096 heldout, 120 epochs / 1,680 Adam updates / batch 2,048. This is an actual custom-cloud learning experiment, not the upstream 296k-point validation or CUDA comparison.

- Pilot 1024 points: 2.39829 s GPU-synchronized trace, all 1024 rows finite and nonnegative targets.
- Full four-sun trace synchronized stages 19.4755 / 20.0192 / 19.8153 / 19.8554 s = 79.1654 s. Four full-depth stages 4.576823 s total. Whole four-sun sample generation from previously baked density, including CPU filtering and subprocess/UI-independent host work: 107.692098 s. The initial density/details support bake is a separate pilot.
- Three identical initializations/orders per backend. No test-based model selection. Vulkan actual outputs are byte-identical across all three runs, likewise HIP per-backend; outputs between backends differ slightly in the optimizer math/FP32 ordering, not bit-identical.

| Metric | Vulkan native | HIP PyTorch |
|---|---:|---:|
| Training synchronized wall, s (all 3) | 0.789107, 0.848133, 0.701094 | 4.373176, 3.358914, 3.319346 |
| Median training synchronized wall, s | 0.789107 | 3.358914 |
| Median setup (excludes context/process bringup), s | 0.0312005 | 0.0043531 |
| Median actual GPU timestamps / event span, s | 0.527203 | 3.254183 |
| Heldout two-channel MAE, untrained -> trained | 0.558353 -> 0.113437 | 0.558353 -> 0.114975 |
| Heldout total-light MAE, untrained -> trained | 1.116679 -> 0.206019 | 1.116679 -> 0.209224 |
| Train two-channel MAE | 0.109246 | 0.110923 |

Vulkan synchronized training-wall ratio 4.256x; the Vulkan GPU sum measures individual command-buffer gradient/Adam dispatch intervals, while HIP event measurements are the whole stream interval including GPU idle time. Do not compare the two GPU-only metrics as interchangeable. Setup includes input load/upload and initialization (not whole process lifetime; first HIP setup includes library warm-up). Native process wall 1.176538/1.021617/0.874541 s includes context creation and shutdown; HIP runs in a single already imported PyTorch process. Do not mix cold and warm process results. All holdout targets/predictions finite. No same-hardware CUDA run, no claim equivalent to full upstream data.

Rendering uses the actual selected Vulkan trained 194-param network and original volume, not a pretrained release weight; local learned shader hash is checked, and direct-only comparison uses the same geometry/light. The original shape, teacher data, learned network and video remain excluded.
