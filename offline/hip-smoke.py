"""Bounded HIP path-target/MLP smoke test; never overwrites release weights."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

parser = argparse.ArgumentParser()
parser.add_argument("--sun", nargs="+", type=int, choices=range(4), default=[0, 1])
parser.add_argument("--epochs", type=int, default=40)
args = parser.parse_args()
if args.epochs <= 0:
    raise ValueError("epochs must be positive")
assert torch.cuda.is_available() and torch.version.hip, "AMD ROCm PyTorch required"
device = torch.device("cuda:0")
torch.manual_seed(493)
torch.set_num_threads(4)
groups = []
for sun in args.sun:
    a = np.fromfile(f"data/train-sample{sun}.bin", np.float32).reshape(-1, 14)
    b = np.fromfile(f"data/control-sample{sun}.bin", np.float32).reshape(-1, 14)
    assert a.shape == b.shape and np.array_equal(a[:, :12], b[:, :12])
    assert len(a) >= 32 and np.isfinite(a).all() and np.isfinite(b).all()
    assert (a[:, 12:] >= 0).all()
    groups.append(a)
all_records = torch.tensor(np.concatenate(groups), device=device)
indices = torch.randperm(len(all_records), device=device)
cut = int(0.8 * len(indices))
train, test = all_records[indices[:cut]], all_records[indices[cut:]]
mu, sd = train[:, :12].mean(0), train[:, :12].std(0).clamp_min(1.e-3)
x, y = (train[:, :12] - mu) / sd, torch.sqrt(train[:, 12:])
test_x = (test[:, :12] - mu) / sd
model = nn.Sequential(nn.Linear(12, 8), nn.ReLU(), nn.Linear(8, 8),
                      nn.ReLU(), nn.Linear(8, 2)).to(device)
optim = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=1.e-5)
def score():
    with torch.no_grad():
        return (model(test_x).clamp_min(0).square() - test[:, 12:]).abs().mean().item()
first = score()
for epoch in range(args.epochs):
    for idx in torch.randperm(len(x), device=device).split(256):
        diff = model(x[idx]) - y[idx]
        loss = (diff[:, 0].square() + 2 * diff[:, 1].square()).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
last = score()
torch.cuda.synchronize()
result = {"device": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
          "hip": torch.version.hip, "suns": args.sun, "epochs": args.epochs,
          "train": len(train), "holdout": len(test),
          "parameters": sum(p.numel() for p in model.parameters()),
          "holdout_channel_mean_absolute_error_before": first,
          "holdout_channel_mean_absolute_error_after": last,
          "purpose": "Small training smoke; not full upstream training or quality benchmark."}
print(json.dumps(result, indent=2))
assert result["parameters"] == 194 and np.isfinite(last) and last < first
path = Path("data/hip-validation")
path.mkdir(exist_ok=True, parents=True)
(path / "training-smoke.json").write_text(json.dumps(result, indent=2) + "\n")
