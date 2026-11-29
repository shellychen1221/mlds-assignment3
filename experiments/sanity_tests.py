"""Fast deterministic validation tests for FedAvg and the Laplace mechanism.

Each test states a PREDICTION derived from theory, runs the code, and checks that the
output matches. Run from the repo root:  python experiments/sanity_tests.py
"""
import copy
import math
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
from data import load_federated
from model import MLP, train_local, evaluate
from fedavg import aggregate, run_fedavg, evaluate_all
from dp import add_laplace_noise

results = []


def report(name, prediction, observed, passed):
    results.append((name, passed))
    print(f"\n[{'PASS' if passed else 'FAIL'}] {name}")
    print(f"  prediction: {prediction}")
    print(f"  observed:   {observed}")


def max_weight_diff(sd1, sd2):
    return max((sd1[k] - sd2[k]).abs().max().item() for k in sd1)


clients = load_federated(seed=0)

# T1. Untrained model behaves like random guessing over 62 classes
torch.manual_seed(0)
loss, acc = evaluate_all(MLP(), clients, "val")
report("T1 untrained model = random guessing",
       f"loss close to ln(62) = {math.log(62):.3f}",
       f"loss = {loss:.3f}, accuracy = {acc:.3f}",
       abs(loss - math.log(62)) < 0.15)

# T2. Aggregating identical models returns the same model (averaging is a no-op)
torch.manual_seed(1)
sd = MLP().state_dict()
agg = aggregate([copy.deepcopy(sd) for _ in range(5)], [10, 200, 37, 1, 999])
d = max_weight_diff(sd, agg)
report("T2 average of identical models is unchanged",
       "max |weight difference| ~ 0 for any client sizes",
       f"max |weight difference| = {d:.2e}", d < 1e-6)

# T3. Weighted average matches a hand computation (n = 300 and 100 -> 0.75 / 0.25)
a = {"w": torch.full((2, 2), 4.0)}
b = {"w": torch.full((2, 2), 8.0)}
val = aggregate([a, b], [300, 100])["w"][0, 0].item()
report("T3 weighted average uses n_k / n",
       "0.75 * 4 + 0.25 * 8 = 5.0 (a plain mean would give 6.0)",
       f"{val:.4f}", abs(val - 5.0) < 1e-6)

# T4. Aggregation does not depend on client order
sds, ns = [], []
for k in range(4):
    torch.manual_seed(k); sds.append(MLP().state_dict()); ns.append(50 + 30 * k)
d = max_weight_diff(aggregate(sds, ns), aggregate(sds[::-1], ns[::-1]))
report("T4 aggregation is order-invariant",
       "reversing the client order changes weights only by float rounding (< 1e-6)",
       f"max |weight difference| = {d:.2e}", d < 1e-6)

# T5. lr = 0: clients cannot move, so the global model never changes
torch.manual_seed(0)
init_sd = copy.deepcopy(MLP().state_dict())
model, hist = run_fedavg(clients, C=0.1, E=2, rounds=3, lr=0.0, seed=0, verbose=False)
d = max_weight_diff(init_sd, model.state_dict())
report("T5 zero learning rate freezes the global model",
       "weights identical to initialization; accuracy constant across rounds",
       f"max |weight difference| = {d:.2e}; val acc per round = {[round(x, 4) for x in hist['val_acc']]}",
       d < 1e-6 and len(set(hist["val_acc"])) == 1)

# T6. One client holding ALL data, C = 1, E = 1  ==  one epoch of centralized SGD
X_all = np.concatenate([c["train"][0] for c in clients])
y_all = np.concatenate([c["train"][1] for c in clients])
one_client = [{"train": (X_all, y_all), "val": clients[0]["val"]}]
fed_model, _ = run_fedavg(one_client, C=1.0, E=1, rounds=1, lr=0.1, seed=0, verbose=False)
torch.manual_seed(0)
central = MLP()
train_local(central, X_all, y_all, epochs=1, lr=0.1, seed=0 * 100000 + 1 * 1000 + 0)  # same seed formula
d = max_weight_diff(fed_model.state_dict(), central.state_dict())
report("T6 FedAvg with one client reduces to centralized SGD",
       "identical weights (FedAvg adds nothing when there is a single client)",
       f"max |weight difference| = {d:.2e}", d < 1e-6)

# T7. Random labels: if there is no leakage, the model cannot beat chance on clean val data
rng = np.random.default_rng(0)
shuffled = [{"train": (c["train"][0], rng.permutation(c["train"][1])), "val": c["val"]}
            for c in clients]
_, hist = run_fedavg(shuffled, C=0.1, E=5, rounds=30, lr=0.1, seed=0, verbose=False)
majority = np.bincount(np.concatenate([c["train"][1] for c in clients])).max() / len(y_all)
report("T7 shuffled labels give chance-level validation accuracy",
       f"val acc near the majority-class rate ({majority:.3f}), far below 0.76",
       f"val acc after 30 rounds = {hist['val_acc'][-1]:.3f}",
       hist["val_acc"][-1] < 0.10)

# T8. Laplace noise has the theoretical statistics: mean 0, E|eps| = b, Var = 2 b^2
rng = np.random.default_rng(0)
zeros = np.zeros((5000, 784), dtype=np.float32)
ok, lines = True, []
for bb in [0.0, 0.1, 0.5, 2.0]:
    eps = add_laplace_noise(zeros, bb, rng)
    m, mad, var = eps.mean(), np.abs(eps).mean(), eps.var()
    ok &= abs(m) < 0.01 + 0.01 * bb and abs(mad - bb) < 0.01 + 0.01 * bb and abs(var - 2 * bb**2) < 0.01 + 0.02 * bb**2
    lines.append(f"b={bb}: mean={m:+.4f}, E|eps|={mad:.4f}, var={var:.4f} (2b^2={2 * bb**2:.4f})")
report("T8 Laplace noise matches its distribution",
       "mean = 0, E|eps| = b, variance = 2b^2 (b = 0 gives exactly no noise)",
       "\n              ".join(lines), ok)

print(f"{sum(p for _, p in results)}/{len(results)} tests passed")
for name, p in results:
    print(f"  {'PASS' if p else 'FAIL'}  {name}")