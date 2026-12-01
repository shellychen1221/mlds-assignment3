"""Edge-case tests: each one forces the edge case to actually happen and checks the result.

E1  C so small that C*K rounds to 0          -> exactly 1 client per round
E2  tiny clients (n = 1, 2, 3, 5)            -> split never crashes; n >= 2 always gets >= 1 val sample
E3  data isolation between clients           -> a client's data only affects the model if that client is selected
E4  Ray with fewer CPUs than clients/round   -> actors queue, every round still completes
"""
import copy
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
from data import load_federated, split_client
from fedavg import run_fedavg, client_update

clients = load_federated(seed=0)
results = []


def report(name, prediction, observed, passed):
    results.append((name, passed))
    print(f"\n[{'PASS' if passed else 'FAIL'}] {name}\n  prediction: {prediction}\n  observed:   {observed}")


# E1 
_, hist = run_fedavg(clients, C=0.001, E=1, rounds=5, lr=0.1, seed=0, verbose=False)
sizes = [len(s) for s in hist["selected"]]
report("E1 C = 0.001 (C x K = 0.1 rounds to 0)",
       "max(1, round(C*K)) selects exactly 1 client every round",
       f"clients selected per round = {sizes}", sizes == [1] * 5)

# E2 
lines, ok = [], True
for n in [1, 2, 3, 5]:
    X = np.random.default_rng(n).random((n, 784)).astype(np.float32)
    y = np.arange(n) % 62
    (Xtr, ytr), (Xva, yva) = split_client(X, y)
    lines.append(f"n={n}: train {len(ytr)}, val {len(yva)}")
    ok &= len(ytr) + len(yva) == n and len(ytr) >= 1 and (n < 2 or len(yva) >= 1)
report("E2 tiny synthetic clients",
       "no crash; train >= 1 always; val >= 1 whenever n >= 2 (n = 1 cannot be split)",
       "; ".join(lines), ok)

# E3 
def final_weights(cl):
    m, h = run_fedavg(cl, C=0.1, E=2, rounds=3, lr=0.1, seed=0, verbose=False)
    return m.state_dict(), h["selected"]

def max_diff(a, b):
    return max((a[k] - b[k]).abs().max().item() for k in a)

base, selected = final_weights(clients)
used = {k for rnd in selected for k in rnd}
unused = next(k for k in range(len(clients)) if k not in used)
used_one = selected[0][0]

wiped = copy.deepcopy(clients)
wiped[unused]["train"] = (np.zeros_like(wiped[unused]["train"][0]), wiped[unused]["train"][1])
d_unused = max_diff(base, final_weights(wiped)[0])

wiped = copy.deepcopy(clients)
wiped[used_one]["train"] = (np.zeros_like(wiped[used_one]["train"][0]), wiped[used_one]["train"][1])
d_used = max_diff(base, final_weights(wiped)[0])
report("E3 data isolation (3 FedAvg rounds, same seed)",
       "replacing the images of a client that was never selected changes nothing; "
       "replacing a selected client's images does change the model (control)",
       f"never-selected client {unused}: max weight diff = {d_unused:.1e}; "
       f"selected client {used_one}: max weight diff = {d_used:.1e}",
       d_unused == 0.0 and d_used > 0.0)

# E4 
import ray
from fedavg_ray import init_ray, run_fedavg_ray
init_ray(num_cpus=2)
cpus = int(ray.cluster_resources()["CPU"])
t0 = time.time()
_, h = run_fedavg_ray(clients, clients_per_round=4, E=2, rounds=3, verbose=False)
ray.shutdown()
report(f"E4 Ray limited to {cpus} CPUs with 4 clients per round",
       "actors wait for a free CPU, but every round completes (no deadlock)",
       f"3/3 rounds completed in {time.time() - t0:.1f} s; seconds per round = "
       f"{[round(t, 2) for t in h['round_time']]}", len(h["round_time"]) == 3)

print("\n" + "=" * 60)
print(f"{sum(p for _, p in results)}/{len(results)} edge-case tests passed")