import numpy as np

# Names of the 62 classes: digits 0-9, uppercase A-Z, lowercase a-z
CLASS_NAMES = [str(i) for i in range(10)] + \
              [chr(ord('A') + i) for i in range(26)] + \
              [chr(ord('a') + i) for i in range(26)]


def load_clients(path="data/train_data.npy", invert=True):
    """Load the 100 clients. Returns a list of (X, y) tuples, one per client."""
    raw = np.load(path, allow_pickle=True)
    clients = []
    for c in raw:
        # Flatten each 28x28 image into a 784-dim vector for the fully connected network
        X = np.asarray(c["images"], dtype=np.float32).reshape(-1, 784)
        if invert:
            X = 1.0 - X  # background 1 -> 0, strokes become bright; stabilizes training
        y = np.asarray(c["labels"], dtype=np.int64)
        clients.append((X, y))
    return clients


def load_test(path="data/test_data.npy", invert=True):
    """Load the held-out test set. Use ONLY for final evaluation, never for training."""
    raw = np.load(path, allow_pickle=True)[0]
    X = np.asarray(raw["images"], dtype=np.float32).reshape(-1, 784)
    if invert:
        X = 1.0 - X
    y = np.asarray(raw["labels"], dtype=np.int64)
    return X, y


def split_client(X, y, val_frac=0.2, rng=None):
    """Shuffle one client's local data and split it into 80% train / 20% validation."""
    rng = rng if rng is not None else np.random.default_rng(0)
    n = len(y)
    idx = rng.permutation(n)  # random shuffle
    # Edge case: guarantee at least 1 sample in both train and validation
    n_val = min(max(1, int(round(n * val_frac))), n - 1)
    train = (X[idx[n_val:]], y[idx[n_val:]])
    val = (X[idx[:n_val]], y[idx[:n_val]])
    return train, val


def load_federated(path="data/train_data.npy", seed=0, invert=True):
    """Load all clients and split each one locally into train/val."""
    rng = np.random.default_rng(seed)
    out = []
    for X, y in load_clients(path, invert=invert):
        tr, va = split_client(X, y, rng=rng)
        out.append({"train": tr, "val": va})
    return out