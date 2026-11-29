import argparse
import json
import numpy as np
import torch
from data import load_federated, load_test
from fedavg import run_fedavg, plot_history
from model import evaluate


def add_laplace_noise(X, b, rng):
    """Laplace mechanism: X' = X + eps, with each eps_ij ~ Laplace(0, b) drawn independently."""
    if b < 0:
        raise ValueError("noise scale b must be >= 0")
    if b == 0:
        return X.copy()  # edge case: b = 0 means no perturbation
    return (X + rng.laplace(loc=0.0, scale=b, size=X.shape)).astype(np.float32)


def perturb_clients(clients, b, seed=0):
    """Each client perturbs its own local TRAINING images once, before training starts.
    Noise is drawn once (not every epoch): re-drawing would let training average the
    noise away and would leak more information about the original images."""
    rng = np.random.default_rng(seed)
    out = []
    for c in clients:
        X, y = c["train"]
        out.append({"train": (add_laplace_noise(X, b, rng), y),
                    "val": c["val"]})  # validation stays clean: it measures true model quality
    return out


def run_dp(b, C=0.1, E=10, rounds=200, lr=0.1, seed=0, verbose=True):
    clients = perturb_clients(load_federated(seed=0), b, seed=seed)
    model, hist = run_fedavg(clients, C=C, E=E, rounds=rounds, lr=lr, seed=seed, verbose=verbose)
    X_test, y_test = load_test()  # clean held-out test set, used only after training
    loss_sum, correct, n = evaluate(model, X_test, y_test)
    hist["test_acc"], hist["test_loss"], hist["b"] = correct / n, loss_sum / n, b
    return model, hist


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--b", type=float, default=0.5)
    parser.add_argument("--rounds", type=int, default=200)
    args = parser.parse_args()

    _, hist = run_dp(args.b, rounds=args.rounds)
    print(f"\nLaplace b={args.b}: train acc {hist['train_acc'][-1]:.4f} "
          f"| val acc {hist['val_acc'][-1]:.4f} | test acc {hist['test_acc']:.4f}")
    with open(f"results/dp_b{args.b}.json", "w") as f:
        json.dump(hist, f)
    plot_history(hist, f"FedAvg with Laplace noise (b={args.b})", f"plots/dp_b{args.b}.png")
    print(f"Saved plots/dp_b{args.b}.png and results/dp_b{args.b}.json")