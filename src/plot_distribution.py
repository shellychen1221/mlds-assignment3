import numpy as np
import matplotlib.pyplot as plt
from data import load_clients, CLASS_NAMES

clients = load_clients()
all_y = np.concatenate([y for _, y in clients])       # labels from all clients combined
counts = np.bincount(all_y, minlength=62)             # number of samples per class
n_per_client = np.array([len(y) for _, y in clients]) # number of samples per client

# Print summary statistics for the report
print(f"clients: {len(clients)}, total samples: {len(all_y)}")
print(f"samples per client: min {n_per_client.min()}, max {n_per_client.max()}, "
      f"mean {n_per_client.mean():.1f}")
print(f"digits {counts[:10].sum()}, uppercase {counts[10:36].sum()}, "
      f"lowercase {counts[36:].sum()}")
print(f"smallest class: {CLASS_NAMES[counts.argmin()]} ({counts.min()}), "
      f"largest class: {CLASS_NAMES[counts.argmax()]} ({counts.max()})")

# Color by group: blue = digits, orange = uppercase, green = lowercase
colors = ["tab:blue"] * 10 + ["tab:orange"] * 26 + ["tab:green"] * 26

# ---- Figure 1: overall class distribution ----
fig, ax = plt.subplots(figsize=(14, 4))
ax.bar(range(62), counts, color=colors)
ax.set_xticks(range(62))
ax.set_xticklabels(CLASS_NAMES, fontsize=7)
ax.set_xlabel("Class")
ax.set_ylabel("Number of samples")
ax.set_title("Overall class distribution (blue: digits, orange: uppercase, green: lowercase)")
plt.tight_layout()
plt.savefig("plots/class_dist_overall.png", dpi=150)

# ---- Figure 2: five clients (smallest, largest, and three in between) ----
order = np.argsort(n_per_client)  # client ids sorted by dataset size
chosen = [order[0], order[25], order[50], order[75], order[-1]]
fig, axes = plt.subplots(5, 1, figsize=(14, 11), sharex=True)
for ax, cid in zip(axes, chosen):
    c = np.bincount(clients[cid][1], minlength=62)
    ax.bar(range(62), c, color=colors)
    ax.set_title(f"Client {cid}: n={len(clients[cid][1])}, "
                 f"classes present={np.count_nonzero(c)}/62", fontsize=10)
    ax.set_ylabel("Count")
axes[-1].set_xticks(range(62))
axes[-1].set_xticklabels(CLASS_NAMES, fontsize=7)
plt.tight_layout()
plt.savefig("plots/class_dist_5clients.png", dpi=150)

# ---- Figure 3: histogram of local dataset sizes ----
fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(n_per_client, bins=20)
ax.set_xlabel("Samples per client")
ax.set_ylabel("Number of clients")
ax.set_title("Local dataset size across 100 clients")
plt.tight_layout()
plt.savefig("plots/samples_per_client.png", dpi=150)

print("Saved 3 figures to plots/")