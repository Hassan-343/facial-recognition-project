"""Plots every numeric series in the 50-epoch history.json."""
import json
import matplotlib.pyplot as plt
from common import ROOT, RUN

h = json.loads((RUN / "history.json").read_text())
if isinstance(h, list):
    h = {k: [row[k] for row in h] for k in h[0]}
series = {k: v for k, v in h.items()
          if isinstance(v, list) and v and isinstance(v[0], (int, float)) and k != "epoch"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for k, v in series.items():
    axes[0 if "loss" in k.lower() else 1].plot(range(1, len(v) + 1), v, label=k)
for ax, title in zip(axes, ("Loss", "Validation and other metrics")):
    ax.set_title(title); ax.set_xlabel("Epoch"); ax.legend()
(ROOT / "results").mkdir(exist_ok=True)
plt.tight_layout(); plt.savefig(ROOT / "results" / "training_curves.png")
