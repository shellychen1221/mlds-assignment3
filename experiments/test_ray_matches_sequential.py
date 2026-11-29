"""Validation: Ray FedAvg must give the same global model as sequential FedAvg.

Both versions use the same seed, the same client selection, and the same per-client
training seeds, so the only difference is WHERE client updates run (in parallel actors
vs. one after another). If parallelism is implemented correctly, the final weights
should be identical up to floating-point noise.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import ray
import torch
from data import load_federated
from fedavg import run_fedavg
from fedavg_ray import run_fedavg_ray, init_ray

ROUNDS, E, M = 5, 2, 4  # short run: 5 rounds, 2 local epochs, 4 clients/round

clients = load_federated(seed=0)
seq_model, seq_hist = run_fedavg(clients, C=M / len(clients), E=E, rounds=ROUNDS,
                                 lr=0.1, seed=0, verbose=False)

init_ray()
ray_model, ray_hist = run_fedavg_ray(clients, clients_per_round=M, E=E, rounds=ROUNDS,
                                     lr=0.1, seed=0, verbose=False)
ray.shutdown()

same_clients = seq_hist["selected"] == ray_hist["selected"]
max_diff = max((seq_model.state_dict()[k] - ray_model.state_dict()[k]).abs().max().item()
               for k in seq_model.state_dict())
print(f"same clients selected every round: {same_clients}")
print(f"max |weight difference|: {max_diff:.2e}")
print(f"val acc  sequential {seq_hist['val_acc'][-1]:.4f} | ray {ray_hist['val_acc'][-1]:.4f}")
print("PASS" if same_clients and max_diff < 1e-5 else "FAIL")