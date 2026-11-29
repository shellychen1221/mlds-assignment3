"""Validation: is non-IID data really why FedAvg trails centralized training?

Prediction: if I keep every client's dataset SIZE but redistribute the samples uniformly
at random (IID), client updates point in similar directions, so FedAvg should converge
faster and reach higher accuracy than on the real (non-IID) partition. The gap between
clients' individual accuracies should also shrink.
"""
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import matplotlib.pyplot as plt
from data import load_clients, split_client
from fedavg import run_fedavg
from model import evaluate

ROUNDS, C, E = 100, 0.1, 10


def make_partition(iid, seed=0):
    raw = load_clients()
    sizes = [len(y) for _, y in raw]
    if iid:  # pool everything, shuffle, and deal back out with the SAME client sizes
        X = np.concatenate([x for x, _ in raw]); y = np.concatenate([y for _, y in raw])
        perm = np.random.default_rng(seed).permutation(len(y))
        X, y = X[perm], y[perm]
        bounds = np.cumsum([0] + sizes)
        raw = [(X[bounds[i]:bounds[i + 1]], y[bounds[i]:bounds[i + 1]]) for i in range(len(sizes))]
    rng = np.random.default_rng(seed)
    out = []
    for X, y in raw:
        tr, va = split_client(X, y, rng=rng)
        out.append({"train": tr, "val": va})
    return out


results = {}
for name, iid in [("non-IID (real)", False), ("IID (shuffled)", True)]:
    clients = make_partition(iid)
    n_classes = [len(np.unique(c["train"][1])) for c in clients]
    model, hist = run_fedavg(clients, C=C, E=E, rounds=ROUNDS, lr=0.1, seed=0, verbose=False)
    per_client = [evaluate(model, *c["val"])[1] / len(c["val"][1]) for c in clients]
    results[name] = {"val_acc": hist["val_acc"], "per_client_val_acc": per_client,
                     "classes_per_client": n_classes}
    print(f"{name:15s} | classes/client {np.mean(n_classes):.1f} | final val acc "
          f"{hist['val_acc'][-1]:.4f} | per-client acc std {np.std(per_client):.4f} "
          f"| rounds to 70% val: {next((i + 1 for i, a in enumerate(hist['val_acc']) if a >= 0.70), 'never')}")

with open("results/iid_vs_noniid.json", "w") as f:
    json.dump(results, f)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
for name, r in results.items():
    ax1.plot(range(1, ROUNDS + 1), r["val_acc"], label=name)
ax1.axhline(0.70, color="gray", ls=":", lw=1)
ax1.set_xlabel("Communication round"); ax1.set_ylabel("Aggregated validation accuracy")
ax1.set_title(f"IID vs. non-IID partition (C={C}, E={E})"); ax1.legend()

# Non-standard plot: distribution of each client's accuracy under the final global model
data = [results[n]["per_client_val_acc"] for n in results]
parts = ax2.violinplot(data, showmedians=True)
for i, d in enumerate(data, start=1):
    ax2.scatter(np.random.default_rng(i).normal(i, 0.04, len(d)), d, s=8, alpha=0.5, color="k")
ax2.set_xticks([1, 2]); ax2.set_xticklabels(list(results))
ax2.set_ylabel("Validation accuracy of the global model on each client")
ax2.set_title("Per-client accuracy (fairness across 100 clients)")
plt.tight_layout()
plt.savefig("plots/iid_vs_noniid.png", dpi=150)
print("Saved plots/iid_vs_noniid.png and results/iid_vs_noniid.json")