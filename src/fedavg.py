import argparse
import copy
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from data import load_federated
from model import MLP, train_local, evaluate


def client_update(global_model, X, y, epochs, lr, batch_size, seed):
    """One client: copy the global model, train it on local data, return new weights."""
    local_model = copy.deepcopy(global_model)  # never modify the global model directly
    train_local(local_model, X, y, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed)
    return local_model.state_dict()


def aggregate(state_dicts, n_samples):
    """FedAvg server step: weighted average of client weights, weights = n_k / sum(n)."""
    total = float(sum(n_samples))
    new_state = {}
    for key in state_dicts[0]:
        new_state[key] = sum(sd[key] * (n / total) for sd, n in zip(state_dicts, n_samples))
    return new_state


def evaluate_all(model, clients, split):
    """Aggregate loss/accuracy over ALL clients for a split ('train' or 'val').
    Sums are pooled before dividing, so larger clients count proportionally."""
    loss_sum, correct, n = 0.0, 0, 0
    for c in clients:
        l, k, m = evaluate(model, *c[split])
        loss_sum += l; correct += k; n += m
    return loss_sum / n, correct / n


def run_fedavg(clients, C=0.1, E=5, rounds=200, lr=0.1, batch_size=32, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    global_model = MLP()
    K = len(clients)
    m = max(1, int(round(C * K)))  # edge case: always select at least one client
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "selected": []}

    for r in range(1, rounds + 1):
        selected = rng.choice(K, size=m, replace=False)  # sample m distinct clients
        states, sizes = [], []
        for k in selected:
            X, y = clients[k]["train"]
            states.append(client_update(global_model, X, y, E, lr, batch_size,
                                        seed=seed * 100000 + r * 1000 + int(k)))
            sizes.append(len(y))  # server knows each client's sample count
        global_model.load_state_dict(aggregate(states, sizes))

        for split in ("train", "val"):
            loss, acc = evaluate_all(global_model, clients, split)
            history[f"{split}_loss"].append(loss)
            history[f"{split}_acc"].append(acc)
        history["selected"].append([int(k) for k in selected])
        if verbose and (r % 10 == 0 or r == 1):
            print(f"round {r:3d} | train loss {history['train_loss'][-1]:.3f} "
                  f"acc {history['train_acc'][-1]:.3f} | val loss {history['val_loss'][-1]:.3f} "
                  f"acc {history['val_acc'][-1]:.3f}")
    return global_model, history


def plot_history(history, title, path):
    rounds = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(rounds, history["train_loss"], label="train")
    ax1.plot(rounds, history["val_loss"], label="validation")
    ax1.set_xlabel("Communication round"); ax1.set_ylabel("Cross-entropy loss")
    ax1.set_title(f"{title}: loss"); ax1.legend()
    ax2.plot(rounds, history["train_acc"], label="train")
    ax2.plot(rounds, history["val_acc"], label="validation")
    ax2.set_xlabel("Communication round"); ax2.set_ylabel("Accuracy")
    ax2.set_title(f"{title}: accuracy"); ax2.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--C", type=float, default=0.1)
    parser.add_argument("--E", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    clients = load_federated(seed=0)
    _, hist = run_fedavg(clients, C=args.C, E=args.E, rounds=args.rounds,
                         lr=args.lr, seed=args.seed)
    tag = f"C{args.C}_E{args.E}"
    with open(f"results/fedavg_{tag}.json", "w") as f:
        json.dump(hist, f)
    plot_history(hist, f"FedAvg (C={args.C}, E={args.E})", f"plots/fedavg_{tag}.png")
    print(f"Saved plots/fedavg_{tag}.png and results/fedavg_{tag}.json")