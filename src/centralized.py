import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from data import load_federated
from model import MLP, train_local, evaluate

EPOCHS = 30
LR = 0.05
BATCH_SIZE = 32

# Pool every client's local train and val splits (the same splits FedAvg will use)
clients = load_federated(seed=0)
X_tr = np.concatenate([c["train"][0] for c in clients])
y_tr = np.concatenate([c["train"][1] for c in clients])
X_va = np.concatenate([c["val"][0] for c in clients])
y_va = np.concatenate([c["val"][1] for c in clients])
print(f"pooled train: {len(y_tr)}, pooled val: {len(y_va)}")

torch.manual_seed(0)
model = MLP()
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

for epoch in range(1, EPOCHS + 1):
    train_local(model, X_tr, y_tr, epochs=1, batch_size=BATCH_SIZE, lr=LR, seed=epoch)
    for split, (X, y) in {"train": (X_tr, y_tr), "val": (X_va, y_va)}.items():
        loss_sum, correct, n = evaluate(model, X, y)
        history[f"{split}_loss"].append(loss_sum / n)
        history[f"{split}_acc"].append(correct / n)
    print(f"epoch {epoch:2d} | train loss {history['train_loss'][-1]:.3f} "
          f"acc {history['train_acc'][-1]:.3f} | val loss {history['val_loss'][-1]:.3f} "
          f"acc {history['val_acc'][-1]:.3f}")

# Save numbers so later steps can compare against this baseline
with open("results/centralized.json", "w") as f:
    json.dump(history, f)

# Plot learning curves
epochs = range(1, EPOCHS + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(epochs, history["train_loss"], label="train")
ax1.plot(epochs, history["val_loss"], label="validation")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Cross-entropy loss")
ax1.set_title("Centralized baseline: loss"); ax1.legend()
ax2.plot(epochs, history["train_acc"], label="train")
ax2.plot(epochs, history["val_acc"], label="validation")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
ax2.set_title("Centralized baseline: accuracy"); ax2.legend()
plt.tight_layout()
plt.savefig("plots/centralized_baseline.png", dpi=150)
print("Saved plots/centralized_baseline.png and results/centralized.json")