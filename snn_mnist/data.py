from __future__ import annotations

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def make_loaders(
    data_dir: str,
    batch_size: int,
    workers: int = 2,
    calibration_samples: int = 5000,
):
    # Keep pixels in [0, 1]: they are Bernoulli probabilities for rate coding.
    transform = transforms.ToTensor()
    train_set = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    calibration_set = Subset(train_set, range(min(calibration_samples, len(train_set))))

    kwargs = dict(batch_size=batch_size, num_workers=workers, pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **kwargs)
    calibration_loader = DataLoader(calibration_set, shuffle=False, **kwargs)
    return train_loader, test_loader, calibration_loader
