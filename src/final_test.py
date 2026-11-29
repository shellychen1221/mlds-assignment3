import json
import torch
from data import load_federated, load_test
from fedavg import run_fedavg, plot_history
from model import evaluate

# Hyperparameters chosen from the validation sweep (step 8)
C, E, ROUNDS, LR = 0.1, 10, 200, 0.1

clients = load_federated(seed=0)
model, hist = run_fedavg(clients, C=C, E=E, rounds=ROUNDS, lr=LR, seed=0)

# The held-out test set is loaded and touched ONLY here, after training is finished
X_test, y_test = load_test()
loss_sum, correct, n = evaluate(model, X_test, y_test)
test_loss, test_acc = loss_sum / n, correct / n

print(f"\nFinal (C={C}, E={E}, {ROUNDS} rounds)")
print(f"train acc {hist['train_acc'][-1]:.4f} | val acc {hist['val_acc'][-1]:.4f} "
      f"| test acc {test_acc:.4f} (test loss {test_loss:.4f}, n={n})")

torch.save(model.state_dict(), "results/fedavg_final_model.pt")
with open("results/fedavg_final.json", "w") as f:
    json.dump({"C": C, "E": E, "rounds": ROUNDS, "lr": LR,
               "test_acc": test_acc, "test_loss": test_loss, "history": hist}, f)
plot_history(hist, f"FedAvg final (C={C}, E={E})", "plots/fedavg_final.png")
print("Saved results/fedavg_final_model.pt, results/fedavg_final.json, plots/fedavg_final.png")