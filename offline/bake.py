"""Build a periodic cumulus field, its light probes, and the training set."""

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--volumes-only",
    action="store_true",
    help="Build only the runtime textures, skipping training and validation paths.",
)
parser.add_argument("--puffs", type=Path, help="Existing float32 (N,6) ellipsoid parameters, preserving the original noise kernel.")
parser.add_argument("--reuse-density", action="store_true", help="Reuse a previously support-filtered cloud/detail pair.")
parser.add_argument("--trace-points", type=int, default=74000, help="Records per chosen sun, 1..74000.")
parser.add_argument("--sun", type=int, action="append", choices=range(4), help="Optional selected sun(s).")
parser.add_argument("--skip-control", action="store_true", help="Only generate full-path teachers, not the 256-path control.")
args = parser.parse_args()
if not (1 <= args.trace_points <= 74000):
    parser.error("--trace-points must be 1..74000")


root = Path("data")
volumes = root / "volumes"
volumes.mkdir(exist_ok=True, parents=True)
generator = Path(os.environ.get("NEURAL_CLOUDS_GENERATOR", str(root / ("bin/cloud-hip.exe" if os.name == "nt" else "bin/cloud")))).resolve()
rng = np.random.default_rng(790)
puffs = []


def bank(x, z, height, width, drift=0.22):
    # Overlapping thermal plumes, broken up further in the 3D density shader.
    floor = rng.uniform(600, 780)

    def plume(cx, cz, h, r):
        n = max(2, int(h / (0.66 * r)))
        for t in np.linspace(0.15, 0.85, n):
            rr = min(r, h * 0.48) * rng.uniform(0.73, 1.13) * (1.07 - 0.21 * t)
            y = floor + h * t
            ry = min(rr * 1.12, max(120, h * 0.26))
            xx = cx + drift * t * h + r * rng.normal(0, 0.15)
            zz = cz + 0.10 * t * h + r * rng.normal(0, 0.16)
            puffs.append([xx, y, zz, rr, ry, rr * rng.uniform(0.83, 1.17)])
            for _ in range(7):
                d = rng.normal(size=3)
                d = d / np.linalg.norm(d)
                rad = rr * rng.uniform(0.22, 0.55)
                puffs.append(
                    [
                        xx + d[0] * rr * 0.85,
                        y + d[1] * ry * 0.92,
                        zz + d[2] * rr * 0.85,
                        rad,
                        min(ry * 0.65, rad * 1.1),
                        rad,
                    ]
                )

    plume(x, z, height, width * 0.56)
    for _ in range(8):
        a = rng.uniform(0, np.pi * 2)
        d = rng.uniform(0.42, 1.1)
        plume(
            x + np.cos(a) * width * d,
            z + np.sin(a) * width * d * 0.78,
            height * rng.uniform(0.45, 1.1) * (1.15 - 0.54 * d),
            width * rng.uniform(0.28, 0.5),
        )


# Leave a flyable channel between the two largest banks.
for params in [
    (6520, 5300, 2620, 1210),
    (7510, 4260, 1130, 760),
    (5450, 4490, 1030, 620),
    (8600, 5780, 1370, 800),
    (1940, 4280, 2080, 1190),
    (2660, 5810, 1040, 650),
    (11400, 2660, 890, 850),
    (8700, 1460, 790, 770),
    (1210, 8400, 2510, 1320),
    (4880, 9380, 1080, 715),
    (6690, 11100, 2180, 1150),
    (9730, 8610, 2780, 1200),
    (10840, 10020, 950, 1020),
    (2900, 11600, 560, 590),
]:
    bank(*params)
for _ in range(43):
    x, z = rng.uniform(0, 12288, 2)
    if 2700 < x < 7300 and z < 6900:
        continue
    r = rng.uniform(100, 410)
    for _ in range(5):
        puffs.append(
            [
                x + rng.normal() * r * 0.76,
                rng.uniform(670, 910),
                z + rng.normal() * r * 0.48,
                r,
                r * rng.uniform(0.34, 0.8),
                r * 0.86,
            ]
        )

puffs.extend(
    [
        [7130, 2880, 5490, 729, 508, 597],
        [6660, 2760, 5670, 603, 631, 557],
        [6720, 2540, 5150, 586, 591, 278],
        [6900, 3170, 5410, 550, 380, 460],
        [7310, 1985, 4830, 596, 624, 681],
        [7010, 2725, 4920, 449, 514, 444],
        [7420, 3060, 5380, 511, 388, 471],
        [6390, 2960, 5400, 420, 358, 420],
        [7240, 3120, 5210, 377, 385, 380],
        [6870, 2870, 4880, 428, 457, 396],
        [6270, 2870, 5070, 334, 341, 334],
        [6590, 2880, 4680, 310, 348, 345],
    ]
)
if args.puffs is not None:
    custom = np.fromfile(args.puffs, np.float32)
    if not custom.size or custom.size % 6 or not np.isfinite(custom).all():
        raise ValueError("Invalid custom puffs")
    custom = custom.reshape(-1, 6)
    if np.any(custom[:, 3:] <= 0):
        raise ValueError("Puff radii must be positive")
    puffs = custom
if not args.reuse_density:
    np.asarray(puffs, np.float32).tofile(root / "puffs.bin")
    subprocess.run([generator, "density"], check=True)

shape = (384, 128, 384)  # z, altitude, x
rho = np.fromfile(volumes / "cloud.bin", np.uint8).reshape(shape)
# Remove small unsupported fragments before computing any of the light
# fields. A 64 m Gaussian radius spans two grid cells and wraps across seams.
if not args.reuse_density:
    support = gaussian_filter(rho.astype(np.float32), 2.0, mode=("wrap", "nearest", "wrap"))
    weight = np.clip((support - 18.0) / 51.0, 0, 1)
    rho = np.rint(rho * weight * weight * (3 - 2 * weight)).astype(np.uint8)
    rho.tofile(volumes / "cloud.bin")
    del support, weight
# Distance to occupied blocks, periodic across the two horizontal boundaries.
occupied = rho.reshape(192, 2, 64, 2, 192, 2).max((1, 3, 5)) > 0
pad = 20


def distance(mask):
    d = distance_transform_edt(
        np.pad(mask, ((pad, pad), (0, 0), (pad, pad)), mode="wrap")
    )
    return d[pad:-pad, :, pad:-pad]


dist = (distance(occupied) - distance(~occupied)) * 64.0
dist -= np.sign(dist) * 32
print("Cloud fraction", (rho > 0).mean(), "peak", rho.max(), flush=True)
# A continuous outward slope and the fraction of cloud near this point.
# These are independent of lighting and stay valid during the moving sunset.
coarse = rho.reshape(192, 2, 64, 2, 192, 2).mean((1, 3, 5)).astype(np.float32) / 255
mode = ("wrap", "nearest", "wrap")
surface = gaussian_filter(coarse, 1.15, mode=mode)
nx, ny, nz = [
    np.roll(surface, 1, axis) - np.roll(surface, -1, axis) for axis in (2, 1, 0)
]
cover = gaussian_filter(coarse, 4.4, mode=mode)
shape_info = np.stack([0.5 + nx, 0.5 + ny, 0.5 + nz, cover], axis=-1)
shape_info[dist < -180] = 0
np.rint(255 * shape_info.clip(0, 1)).astype(np.uint8).tofile(volumes / "shape.bin")

for i in (args.sun if args.sun is not None else range(2 if args.volumes_only else 4)):
    subprocess.run([generator, "depth", str(i)], check=True)
    # Direct-light visibility is blurred at two scales to give the net context
    # about adjacent lit regions. No multi-bounce radiance is stored here.
    tau = np.fromfile(root / "depth.bin", np.float32).reshape(shape)
    vis = np.exp(-0.55 * tau).reshape(192, 2, 64, 2, 192, 2).mean((1, 3, 5))

    def smooth(radius, vis=vis):
        return gaussian_filter(vis, radius / 64, mode=("wrap", "nearest", "wrap"))

    aux = np.stack(
        [
            0.625 + dist / 2048,
            np.sqrt(tau.reshape(192, 2, 64, 2, 192, 2).mean((1, 3, 5)) / 36),
            smooth(89),
            smooth(390),
        ],
        axis=-1,
    )
    # Constant values beyond the region queried by the shader compress well.
    aux[:, 2:, :, 1:][dist[:, 2:] < -620] = 0
    aux[..., 2:][dist < -180] = 0
    # Two extra sun elevations are for training the moving sunset only.
    output = volumes if i < 2 else root
    np.rint(255 * aux.clip(0, 1)).astype(np.uint8).tofile(output / f"probes{i}.bin")
    if not args.volumes_only:
        suffix = ["-sample", str(args.trace_points)] if args.trace_points != 74000 else []
        cmd = ["trace-sample", str(i), suffix[1]] if suffix else ["trace", str(i)]
        subprocess.run([generator, *cmd], check=True)
        if not args.skip_control:
            cmd[0] = "control-sample" if suffix else "control"
            subprocess.run([generator, *cmd], check=True)
