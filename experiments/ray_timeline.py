"""Non-standard plot for Part 1.2: a timeline (Gantt chart) of Ray client actors.

Each bar is one ClientActor, from the moment the server requests it to the moment it is
killed, split into three phases:
  startup  = request -> actor ready to train (waiting for a free CPU if none is available,
             then process start, imports, data fetch)
  training = local training (E epochs)
  return   = weights sent back -> actor killed
The plot shows (1) whether the 4 selected clients really train at the same time,
(2) that actors exist only within their own round, and (3) where the round time goes.
"""
import json
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import ray
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from data import load_federated
from model import MLP, train_local
from fedavg import aggregate, evaluate_all
from fedavg_ray import init_ray

ROUNDS, M, E, LR = 5, 4, 10, 0.1


@ray.remote
class TimedClientActor:
    def __init__(self, X, y):
        torch.set_num_threads(1)
        self.X, self.y = np.array(X), np.array(y)

    def train(self, global_state, seed):
        t_start = time.time()  # actor is ready: startup has finished
        model = MLP()
        model.load_state_dict(global_state)
        train_local(model, self.X, self.y, epochs=E, lr=LR, seed=seed)
        t_end = time.time()
        return model.state_dict(), len(self.y), t_start, t_end


init_ray()
n_cpus = int(ray.cluster_resources().get("CPU", 0))
clients = load_federated(seed=0)
data_refs = [(ray.put(c["train"][0]), ray.put(c["train"][1])) for c in clients]
rng = np.random.default_rng(0)
torch.manual_seed(0)
global_model = MLP()

records, round_bounds = [], []
t0 = time.time()
for r in range(1, ROUNDS + 1):
    round_start = time.time()
    selected = rng.choice(len(clients), size=M, replace=False)
    t_request = time.time()
    actors = [TimedClientActor.options(num_cpus=1).remote(*data_refs[k]) for k in selected]
    gref = ray.put(global_model.state_dict())
    futures = [a.train.remote(gref, r * 1000 + int(k)) for a, k in zip(actors, selected)]
    outputs = [None] * M
    pending = {f: i for i, f in enumerate(futures)}
    while pending:
        done, _ = ray.wait(list(pending), num_returns=1)
        for f in done:
            i = pending.pop(f)
            outputs[i] = ray.get(f)
            ray.kill(actors[i])
            sd, n, t_s, t_e = outputs[i]
            records.append({"round": r, "slot": i, "client": int(selected[i]),
                            "request": t_request - t0, "train_start": t_s - t0,
                            "train_end": t_e - t0, "killed": time.time() - t0})
    agg_start = time.time()
    global_model.load_state_dict(aggregate([o[0] for o in outputs], [o[1] for o in outputs]))
    _, val_acc = evaluate_all(global_model, clients, "val")
    round_bounds.append({"round": r, "start": round_start - t0, "agg_start": agg_start - t0,
                         "end": time.time() - t0, "val_acc": val_acc})
    print(f"round {r}: {round_bounds[-1]['end'] - round_bounds[-1]['start']:.2f}s, val acc {val_acc:.3f}")
ray.shutdown()

startup = np.mean([x["train_start"] - x["request"] for x in records])
training = np.mean([x["train_end"] - x["train_start"] for x in records])
ret = np.mean([x["killed"] - x["train_end"] for x in records])
print(f"\nCPUs available to Ray: {n_cpus}")
print(f"mean per actor: startup {startup:.2f}s | training {training:.2f}s | return+kill {ret:.2f}s")
with open("results/ray_timeline.json", "w") as f:
    json.dump({"cpus": n_cpus, "actors": records, "rounds": round_bounds}, f)

# ---- Gantt chart ----
colors = {"startup": "#bdbdbd", "training": "tab:blue", "return": "tab:orange"}
fig, ax = plt.subplots(figsize=(12, 0.32 * ROUNDS * M + 2))
labels = []
for x in sorted(records, key=lambda x: (x["round"], x["slot"])):
    row = (x["round"] - 1) * M + x["slot"]
    ax.barh(row, x["train_start"] - x["request"], left=x["request"], color=colors["startup"])
    ax.barh(row, x["train_end"] - x["train_start"], left=x["train_start"], color=colors["training"])
    ax.barh(row, x["killed"] - x["train_end"], left=x["train_end"], color=colors["return"])
    labels.append((row, f"R{x['round']} client {x['client']}"))
for b in round_bounds:  # server-side aggregation + evaluation between rounds
    ax.axvspan(b["agg_start"], b["end"], color="tab:green", alpha=0.15)
labels.sort()
ax.set_yticks([r for r, _ in labels]); ax.set_yticklabels([l for _, l in labels], fontsize=7)
ax.invert_yaxis()
ax.set_xlabel("Wall-clock time since start (s)", labelpad=2)
ax.set_title(f"Ray client actors over {ROUNDS} rounds ({M} clients/round, E={E}, {n_cpus} CPUs)")
ax.legend(handles=[Patch(color=colors["startup"], label=f"queued + actor startup (mean {startup:.2f}s)"),
                   Patch(color=colors["training"], label=f"local training (mean {training:.2f}s)"),
                   Patch(color=colors["return"], label=f"return + kill (mean {ret:.2f}s)"),
                   Patch(color="tab:green", alpha=0.3, label="server: aggregate + evaluate")],
          loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, fontsize=8, frameon=False)
plt.tight_layout()
plt.savefig("plots/ray_timeline.png", dpi=150)
print("Saved plots/ray_timeline.png and results/ray_timeline.json")