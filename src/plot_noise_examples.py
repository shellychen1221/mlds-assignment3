import numpy as np
import matplotlib.pyplot as plt
from data import load_clients, CLASS_NAMES
from dp import add_laplace_noise

B_VALUES = [0, 0.1, 0.25, 0.5, 1.0, 2.0]
X, y = load_clients()[0]
idx = [0, 1, 2, 3]  # four example images from client 0
rng = np.random.default_rng(0)

fig, axes = plt.subplots(len(idx), len(B_VALUES), figsize=(1.6 * len(B_VALUES), 1.7 * len(idx)))
for j, b in enumerate(B_VALUES):
    noisy = add_laplace_noise(X[idx], b, rng)
    for i in range(len(idx)):
        ax = axes[i, j]
        ax.imshow(noisy[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)  # display clipped to [0,1]
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0:
            ax.set_title(f"b = {b}")
        if j == 0:
            ax.set_ylabel(f"label '{CLASS_NAMES[y[idx[i]]]}'")
plt.suptitle("Effect of Laplace noise scale b on training images")
plt.tight_layout()
plt.savefig("plots/dp_noise_examples.png", dpi=150)
print("Saved plots/dp_noise_examples.png")