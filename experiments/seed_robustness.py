"""Validation: is the final test accuracy a lucky draw?

Prediction: with the chosen configuration (C=0.1, E=10, 200 rounds), different random
seeds (model initialization, client sampling, mini-batch order) should give test
accuracies within about 1 percentage point of each other.
"""
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from data import load_federated, load_test
from fedavg import run_fedavg
from model import evaluate

SEEDS = [0, 1, 2]
clients = load_federated(seed=0)
X_test, y_test = load_test()
test_accs, val_accs = [], []
for s in SEEDS:
    model, hist = run_fedavg(clients, C=0.1, E=10, rounds=200, lr=0.1, seed=s, verbose=False)
    _, correct, n = evaluate(model, X_test, y_test)
    test_accs.append(correct / n); val_accs.append(hist["val_acc"][-1])
    print(f"seed {s} | val acc {val_accs[-1]:.4f} | test acc {test_accs[-1]:.4f}")

print(f"\ntest acc mean {np.mean(test_accs):.4f} +/- {np.std(test_accs, ddof=1):.4f} (std over {len(SEEDS)} seeds)")
with open("results/seed_robustness.json", "w") as f:
    json.dump({"seeds": SEEDS, "val_acc": val_accs, "test_acc": test_accs}, f)