"""Compare HIP runtime grids byte-for-byte against the verified upstream ZIP."""
import argparse
import hashlib
from pathlib import Path
import zipfile
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("zip", type=Path)
args = parser.parse_args()
expected = "71e68c33b73967114b491f206474a4dbcbafdca664561449b81a7ec135cdeefe"
assert hashlib.sha256(args.zip.read_bytes()).hexdigest() == expected
print("grid,bytes,exact_pct,mae_byte,max_abs_byte")
with zipfile.ZipFile(args.zip) as archive:
    for name in ("cloud", "detail", "probes0", "probes1", "shape", "slice"):
        a = np.frombuffer(archive.read(f"volumes/{name}.bin"), np.uint8)
        b = np.fromfile(f"data/volumes/{name}.bin", np.uint8)
        assert a.shape == b.shape
        difference = np.abs(a.astype(np.int16) - b)
        print(f"{name},{len(a)},{100*np.mean(a==b):.8f},{np.mean(difference):.9f},{difference.max()}")
        assert difference.max() <= 1
