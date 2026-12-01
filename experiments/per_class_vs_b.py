"""Non-standard plot for Part 2: per-class test accuracy vs. Laplace noise scale b.

Retrains the same 7 models as src/sweep_b.py (same seeds, so the same models) and records,
for every one of the 62 classes, the test accuracy of each model. The heatmap shows which
characters the noise destroys first.
"""
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
import matplotlib.pyplot as plt
from data import load_test, CLASS_NAMES
from dp import run_dp

B_VALUES = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
X_test, y_test = load_test()
acc = np.zeros((len(B_VALUES), 62))
overall = []
for i, b in enumerate(B_VALUES):
    model, hist = run_dp(b, verbose=False)
    with torch.no_grad():
        pred = model(torch.from_numpy(X_test)).argmax(1).numpy()
    for c in range(62):
        mask = y_test == c
        acc[i, c] = (pred[mask] == c).mean()
    overall.append(float((pred == y_test).mean()))
    print(f"b={b:<5} test acc {overall[-1]:.4f} | digits {acc[i, :10].mean():.3f} "
          f"| uppercase {acc[i, 10:36].mean():.3f} | lowercase {acc[i, 36:].mean():.3f}")

# classes that lose the most accuracy between b = 0 and b = 0.25
drop = acc[0] - acc[B_VALUES.index(0.25)]
order = np.argsort(drop)[::-1]
print("\nlargest drops from b=0 to b=0.25:",
      [(CLASS_NAMES[c], round(float(acc[0, c]), 2), round(float(acc[3, c]), 2)) for c in order[:5]])
print("most robust classes at b=0.25:",
      [(CLASS_NAMES[c], round(float(acc[3, c]), 2)) for c in np.argsort(acc[3])[::-1][:5]])
counts = np.bincount(y_test, minlength=62)
print(f"test images per class: min {counts.min()}, median {int(np.median(counts))}, max {counts.max()}")

with open("results/per_class_vs_b.json", "w") as f:
    json.dump({"b": B_VALUES, "per_class_acc": acc.tolist(), "overall": overall,
               "test_counts": counts.tolist()}, f)

fig, ax = plt.subplots(figsize=(15, 3.8))
im = ax.imshow(acc, aspect="auto", cmap="viridis", vmin=0, vmax=1)
ax.set_xticks(range(62)); ax.set_xticklabels(CLASS_NAMES, fontsize=7)
ax.set_yticks(range(len(B_VALUES))); ax.set_yticklabels([f"b = {b}" for b in B_VALUES])
for x in [9.5, 35.5]:
    ax.axvline(x, color="white", lw=2)
ax.set_xlabel("Class (digits | uppercase | lowercase)")
ax.set_title("Per-class test accuracy vs. Laplace noise scale b (FedAvg, C = 0.1, E = 10, 200 rounds)")
fig.colorbar(im, ax=ax, label="Test accuracy", pad=0.01)
plt.tight_layout()
plt.savefig("plots/per_class_vs_b.png", dpi=150)
print("Saved plots/per_class_vs_b.png and results/per_class_vs_b.json")