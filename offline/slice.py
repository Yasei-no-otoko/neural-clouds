"""Export an actual vertical cut through the tall cumulus for the explainer."""

from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

folder = Path("data/volumes")
# The horizontal axis points toward the day sun's azimuth.
row, col = np.mgrid[:400, :800]
dx = -0.72 / np.sqrt(1 - 0.57**2)
dz = np.sqrt(1 - dx**2)
p = np.array([5040 + dz * col * 2, 3670 - row * 2, 6890 + dx * col * 2])


def sample(name, shape, step, channel=None):
    field = np.fromfile(folder / (name + ".bin"), np.uint8).reshape(shape)
    if channel is not None:
        field = field[..., channel]
    return map_coordinates(
        field, p / step - 0.5, order=1, mode="grid-wrap", output=np.float32
    )


density = sample("cloud", (384, 128, 384), 32)
detail = sample("detail", (96, 96, 96), (12288 / 20) / 96)
depth = sample("probes0", (192, 64, 192, 4), 64, 1)
np.stack(
    [np.clip(1.4 * density - 0.84 * detail, 0, 255), depth], axis=-1
).round().astype(np.uint8).tofile(folder / "slice.bin")
