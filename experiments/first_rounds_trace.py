"""Validation: trace the first 10 FedAvg rounds step by step (near-deterministic, fixed seed).

For every round I record, for each selected client k:
  - the client's local training loss under the global model BEFORE local training,
  - the loss of its own local model AFTER E local epochs,
  - the loss of the new AGGREGATED global model on that same client's data,
  - its aggregation weight n_k / sum(n).
Predictions:
  P1  after < before for every client      (local SGD reduces the client's own loss)
  P2  after <= aggregated for every client (averaging pulls the model away from each client's
                                            optimum: client drift on non-IID data)
  P3  aggregated < before on average        (the averaged model still improves on the round's clients)
  P4  weights sum to 1 and are proportional to n_k
  P5  aggregated validation accuracy rises over the first rounds
"""
import copy
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
from data import load_federated
from model import MLP, train_local, evaluate
from fedavg import aggregate, evaluate_all

ROUNDS, C, E, LR, SEED = 10, 0.1, 10, 0.1, 0
clients = load_federated(seed=0)
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
global_model = MLP()
m = max(1, int(round(C * len(clients))))
rows, checks = [], {"P1": True, "P2": True, "P3": True, "P4": True}
_, prev_val = evaluate_all(global_model, clients, "val")
val_curve = [prev_val]

print(f"round | before | after local | aggregated | weight range  | val acc")
for r in range(1, ROUNDS + 1):
    selected = rng.choice(len(clients), size=m, replace=False)
    states, sizes, before, after = [], [], [], []
    for k in selected:
        X, y = clients[k]["train"]
        l, _, n = evaluate(global_model, X, y); before.append(l / n)
        local = copy.deepcopy(global_model)
        train_local(local, X, y, epochs=E, lr=LR, seed=SEED * 100000 + r * 1000 + int(k))
        l, _, n = evaluate(local, X, y); after.append(l / n)
        states.append(local.state_dict()); sizes.append(n)
    weights = np.array(sizes) / sum(sizes)
    global_model.load_state_dict(aggregate(states, sizes))
    agg = [evaluate(global_model, *clients[k]["train"])[0] / len(clients[k]["train"][1]) for k in selected]
    _, val_acc = evaluate_all(global_model, clients, "val")
    val_curve.append(val_acc)

    checks["P1"] &= all(a < b for a, b in zip(after, before))
    checks["P2"] &= all(a <= g for a, g in zip(after, agg))
    checks["P3"] &= np.mean(agg) < np.mean(before)
    checks["P4"] &= abs(weights.sum() - 1) < 1e-9 and np.allclose(weights * sum(sizes), sizes)
    rows.append({"round": r, "clients": [int(k) for k in selected], "weights": weights.tolist(),
                 "loss_before": before, "loss_after_local": after, "loss_aggregated": agg,
                 "val_acc": val_acc})
    print(f"{r:5d} | {np.mean(before):6.3f} | {np.mean(after):11.3f} | {np.mean(agg):10.3f} | "
          f"{weights.min():.3f}-{weights.max():.3f} | {val_acc:.3f}")

checks["P5"] = val_curve[-1] > val_curve[0] and sum(np.diff(val_curve) > 0) >= ROUNDS - 2
print(f"\nval acc: {val_curve[0]:.3f} (init) -> {val_curve[-1]:.3f} after {ROUNDS} rounds; "
      f"increased in {int(sum(np.diff(val_curve) > 0))}/{ROUNDS} rounds")
for name, ok in checks.items():
    print(f"{name}: {'PASS' if ok else 'FAIL'}")
with open("results/first_rounds_trace.json", "w") as f:
    json.dump({"rows": rows, "val_curve": val_curve, "checks": {k: bool(v) for k, v in checks.items()}}, f)