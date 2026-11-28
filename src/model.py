import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class MLP(nn.Module):
    """2-layer fully connected network: 784 -> 128 (ReLU) -> 62."""

    def __init__(self, in_dim=784, hidden=128, n_classes=62):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)  # raw scores (logits); softmax is inside the loss


def train_local(model, X, y, epochs=1, batch_size=32, lr=0.05, seed=0):
    """Train `model` on (X, y) for `epochs` passes with SGD. Modifies model in place."""
    torch.manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
                        batch_size=batch_size, shuffle=True)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()  # compute gradients
            opt.step()       # update weights
    return model


@torch.no_grad()
def evaluate(model, X, y):
    """Return (sum of losses, number of correct predictions, number of samples).
    Returning sums (not averages) lets us correctly aggregate across clients later."""
    model.eval()
    logits = model(torch.from_numpy(X))
    y_t = torch.from_numpy(y)
    loss_sum = nn.functional.cross_entropy(logits, y_t, reduction="sum").item()
    correct = (logits.argmax(dim=1) == y_t).sum().item()
    return loss_sum, correct, len(y)