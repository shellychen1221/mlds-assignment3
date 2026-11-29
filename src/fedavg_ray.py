import argparse
import json
import os
import time
import numpy as np
import ray
import torch
from data import load_federated, load_test
from model import MLP, train_local, evaluate
from fedavg import aggregate, evaluate_all, plot_history


SRC_DIR = os.path.dirname(os.path.abspath(__file__))


def init_ray(num_cpus=None, num_gpus=0):
    """Start Ray and make sure worker processes can import our modules from src/."""
    ray.init(num_cpus=num_cpus or os.cpu_count(), num_gpus=num_gpus, include_dashboard=False,
             runtime_env={"env_vars": {"PYTHONPATH": SRC_DIR}})


@ray.remote
class ClientActor:
    """One selected client in one round. Holds its local data and trains a copy of the model."""

    def __init__(self, client_id, X, y):
        torch.set_num_threads(1)  # each actor uses at most 1 CPU
        self.client_id = client_id
        # Arrays from Ray's object store are read-only; copy so PyTorch can use them safely
        self.X, self.y = np.array(X), np.array(y)

    def train(self, global_state, epochs, lr, batch_size, seed):
        model = MLP()
        model.load_state_dict(global_state)  # start from the current global model
        train_local(model, self.X, self.y, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed)
        return model.state_dict(), len(self.y), os.getpid()


def run_fedavg_ray(clients, clients_per_round=4, E=10, rounds=200, lr=0.1, batch_size=32,
                   seed=0, use_gpu=False, verbose=True):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    global_model = MLP()
    K = len(clients)
    m = max(1, min(clients_per_round, K))  # edge case: 1 <= m <= K

    # Put each client's training data in Ray's object store once, instead of every round
    data_refs = [(ray.put(c["train"][0]), ray.put(c["train"][1])) for c in clients]

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "selected": [], "round_time": [], "worker_pids": []}
    resources = {"num_cpus": 1, "num_gpus": 1 if use_gpu else 0}

    for r in range(1, rounds + 1):
        t0 = time.time()
        selected = rng.choice(K, size=m, replace=False)

        # Create actors ONLY for the clients selected this round
        actors = [ClientActor.options(**resources).remote(int(k), *data_refs[k]) for k in selected]
        global_ref = ray.put(global_model.state_dict())
        futures = [a.train.remote(global_ref, E, lr, batch_size, seed * 100000 + r * 1000 + int(k))
                   for a, k in zip(actors, selected)]
        # Collect results as they finish. An actor holds its CPU for its whole lifetime, so
        # each actor is killed as soon as it returns. Otherwise, with fewer CPUs than
        # clients_per_round, waiting actors could never be scheduled (deadlock).
        outputs = [None] * m
        pending = {f: i for i, f in enumerate(futures)}
        while pending:
            done, _ = ray.wait(list(pending), num_returns=1)
            for f in done:
                i = pending.pop(f)
                outputs[i] = ray.get(f)  # keep the original client order for aggregation
                ray.kill(actors[i])      # free its CPU and memory right away

        states = [o[0] for o in outputs]
        sizes = [o[1] for o in outputs]
        global_model.load_state_dict(aggregate(states, sizes))

        for split in ("train", "val"):
            loss, acc = evaluate_all(global_model, clients, split)
            history[f"{split}_loss"].append(loss)
            history[f"{split}_acc"].append(acc)
        history["selected"].append([int(k) for k in selected])
        history["round_time"].append(time.time() - t0)
        history["worker_pids"].append([o[2] for o in outputs])
        if verbose and (r % 10 == 0 or r == 1):
            print(f"round {r:3d} | train acc {history['train_acc'][-1]:.3f} "
                  f"| val acc {history['val_acc'][-1]:.3f} | {history['round_time'][-1]:.2f}s")
    return global_model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clients_per_round", type=int, default=4)
    parser.add_argument("--E", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    use_gpu = torch.cuda.is_available()
    init_ray(num_gpus=1 if use_gpu else 0)
    print("Ray cluster resources:", ray.cluster_resources())

    clients = load_federated(seed=0)
    model, hist = run_fedavg_ray(clients, args.clients_per_round, args.E, args.rounds,
                                 args.lr, seed=args.seed, use_gpu=use_gpu)

    X_test, y_test = load_test()  # touched only after training
    loss_sum, correct, n = evaluate(model, X_test, y_test)
    print(f"\nRay FedAvg ({args.clients_per_round} clients/round, E={args.E}, {args.rounds} rounds)")
    print(f"train acc {hist['train_acc'][-1]:.4f} | val acc {hist['val_acc'][-1]:.4f} "
          f"| test acc {correct / n:.4f} (test loss {loss_sum / n:.4f})")
    print(f"mean time per round: {np.mean(hist['round_time']):.2f}s")

    hist["test_acc"], hist["test_loss"] = correct / n, loss_sum / n
    with open("results/fedavg_ray.json", "w") as f:
        json.dump(hist, f)
    plot_history(hist, f"Ray FedAvg ({args.clients_per_round} clients/round, E={args.E})",
                 "plots/fedavg_ray.png")
    print("Saved plots/fedavg_ray.png and results/fedavg_ray.json")
    ray.shutdown()