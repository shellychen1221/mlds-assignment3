import json
import os
import numpy as np
import matplotlib.pyplot as plt
from data import load_federated
from fedavg import run_fedavg

C_VALUES = [0.02, 0.05, 0.1]   # 2, 5, 10 clients per round (assignment: C <= 10%)
E_VALUES = [1, 5, 10]          # local epochs per client update
ROUNDS = 200
LR = 0.1

clients = load_federated(seed=0)
results = {}

for C in C_VALUES:
    for E in E_VALUES:
        path = f"results/sweep_C{C}_E{E}.json"
        if os.path.exists(path):
            with open(path) as f:
                hist = json.load(f)
        else:
            print(f"\n=== C={C}, E={E} ===")
            _, hist = run_fedavg(clients, C=C, E=E, rounds=ROUNDS, lr=LR, seed=0, verbose=False)
            with open(path, "w") as f:
                json.dump(hist, f)
        results[(C, E)] = hist
        print(f"C={C:<4} E={E:<2} | final train acc {hist['train_acc'][-1]:.3f} "
              f"| final val acc {hist['val_acc'][-1]:.3f}")

# Figure 1: validation accuracy curves for every (C, E)
fig, axes = plt.subplots(1, len(C_VALUES), figsize=(15, 4), sharey=True)
for ax, C in zip(axes, C_VALUES):
    for E in E_VALUES:
        ax.plot(results[(C, E)]["val_acc"], label=f"E={E}")
    ax.set_title(f"C={C} ({int(round(C * 100))} clients/round)")
    ax.set_xlabel("Communication round")
    ax.legend()
axes[0].set_ylabel("Validation accuracy")
plt.tight_layout()
plt.savefig("plots/sweep_CE_curves.png", dpi=150)

# Figure 2: heatmaps of final train and val accuracy
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, key, name in zip(axes, ["train_acc", "val_acc"], ["Training", "Validation"]):
    grid = np.array([[results[(C, E)][key][-1] for E in E_VALUES] for C in C_VALUES])
    im = ax.imshow(grid, cmap="viridis", vmin=0.5, vmax=0.85)
    for i in range(len(C_VALUES)):
        for j in range(len(E_VALUES)):
            ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", color="white")
    ax.set_xticks(range(len(E_VALUES))); ax.set_xticklabels(E_VALUES)
    ax.set_yticks(range(len(C_VALUES))); ax.set_yticklabels(C_VALUES)
    ax.set_xlabel("Local epochs E"); ax.set_ylabel("Client fraction C")
    ax.set_title(f"{name} accuracy after {ROUNDS} rounds")
    fig.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig("plots/sweep_CE_heatmap.png", dpi=150)
print("\nSaved plots/sweep_CE_curves.png and plots/sweep_CE_heatmap.png")