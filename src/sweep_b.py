import json
import os
import numpy as np
import matplotlib.pyplot as plt
from dp import run_dp

B_VALUES = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
results = {}

for b in B_VALUES:
    path = f"results/dp_b{b}.json"
    if os.path.exists(path):  # reuse finished runs (e.g. b=0 and b=0.5 from step 11)
        with open(path) as f:
            hist = json.load(f)
    else:
        print(f"\n=== b={b} ===")
        _, hist = run_dp(b, verbose=False)
        with open(path, "w") as f:
            json.dump(hist, f)
    results[b] = hist
    print(f"b={b:<5} | final train acc {hist['train_acc'][-1]:.4f} "
          f"| val acc {hist['val_acc'][-1]:.4f} | test acc {hist['test_acc']:.4f}")

train = [results[b]["train_acc"][-1] for b in B_VALUES]
val = [results[b]["val_acc"][-1] for b in B_VALUES]
test = [results[b]["test_acc"] for b in B_VALUES]

# ---- Required plot: final train and test accuracy vs. noise scale b ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, xscale in zip(axes, ["linear", "symlog"]):
    ax.plot(B_VALUES, train, "o-", label="final training accuracy (noisy train data)")
    ax.plot(B_VALUES, test, "s-", label="test accuracy (clean test data)")
    ax.plot(B_VALUES, val, "^--", alpha=0.6, label="final validation accuracy (clean)")
    ax.axhline(1 / 62, color="gray", ls=":", label="random guess (1/62)")
    ax.set_xlabel("Laplace noise scale b")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 0.9)
    if xscale == "symlog":
        ax.set_xscale("symlog", linthresh=0.05)  # spreads out small b values; still shows b=0
        ax.set_xlim(0, 2.5)
        ax.set_xticks(B_VALUES)
        ax.set_xticklabels([str(b) for b in B_VALUES])
        ax.set_title("Same data, symmetric-log x-axis")
    else:
        ax.set_title("Accuracy vs. noise scale b (FedAvg, C=0.1, E=10, 200 rounds)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plots/dp_accuracy_vs_b.png", dpi=150)
print("\nSaved plots/dp_accuracy_vs_b.png")