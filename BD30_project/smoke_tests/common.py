"""Shared tiny model + synthetic data so both smoke tests train the identical workload."""
import torch
import torch.nn as nn

N_SAMPLES, N_CLASSES, IMG = 2048, 5, 32


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Linear(32, N_CLASSES))

    def forward(self, x):
        return self.net(x)


def synthetic_dataset(seed=0):
    """Images whose mean colour encodes the class -> learnable, so accuracy should rise."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, N_CLASSES, (N_SAMPLES,), generator=g)
    x = torch.randn(N_SAMPLES, 3, IMG, IMG, generator=g) * 0.5
    x += (y.float() / N_CLASSES).view(-1, 1, 1, 1)
    return torch.utils.data.TensorDataset(x, y)
