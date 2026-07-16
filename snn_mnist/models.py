from __future__ import annotations

import torch
from torch import nn


class SpikeFunction(torch.autograd.Function):
    """Heaviside forward pass with a fast-sigmoid surrogate gradient."""

    @staticmethod
    def forward(ctx, membrane_minus_threshold: torch.Tensor, slope: float):
        ctx.save_for_backward(membrane_minus_threshold)
        ctx.slope = slope
        return (membrane_minus_threshold >= 0).to(membrane_minus_threshold.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        slope = ctx.slope
        # Keep the peak derivative at 1. A peak of ``slope`` compounds through
        # BPTT and becomes unstable as the number of timesteps grows.
        surrogate = 1.0 / (1.0 + slope * x.abs()).pow(2)
        return grad_output * surrogate, None


def spike(x: torch.Tensor, slope: float = 10.0) -> torch.Tensor:
    return SpikeFunction.apply(x, slope)


class ANN(nn.Module):
    def __init__(self, hidden: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, hidden)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        return self.fc2(self.relu(self.fc1(x)))


class SNN(nn.Module):
    """One-spiking-layer SNN with time-averaged analog readout.

    For BP training, use decay < 1 (LIF). For ANN-to-SNN conversion, use
    decay=1 (IF). Input tensors must remain in [0, 1].
    """

    def __init__(
        self,
        hidden: int = 256,
        timesteps: int = 8,
        encoding: str = "direct",
        decay: float = 0.5,
        threshold: float = 1.0,
        surrogate_slope: float = 10.0,
    ):
        super().__init__()
        if encoding not in {"direct", "rate"}:
            raise ValueError("encoding must be 'direct' or 'rate'")
        self.fc1 = nn.Linear(28 * 28, hidden)
        self.fc2 = nn.Linear(hidden, 10)
        self.timesteps = timesteps
        self.encoding = encoding
        self.decay = decay
        self.threshold = threshold
        self.surrogate_slope = surrogate_slope

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.encoding == "direct":
            return x
        sampled = (torch.rand_like(x) < x).to(x.dtype)
        # Bernoulli sampling is discrete. The straight-through term preserves
        # the sampled forward value while exposing d(encoded)/dx = 1 for
        # adaptive input attacks; EOT then averages over multiple samples.
        return sampled + x - x.detach()

    def forward(self, x: torch.Tensor, return_stats: bool = False):
        x = x.flatten(1)
        membrane = torch.zeros(
            x.shape[0], self.fc1.out_features, device=x.device, dtype=x.dtype
        )
        logits_sum = torch.zeros(x.shape[0], 10, device=x.device, dtype=x.dtype)
        spike_sum = torch.zeros_like(membrane)

        for _ in range(self.timesteps):
            current = self.fc1(self.encode(x))
            membrane = self.decay * membrane + current
            spikes = spike(membrane - self.threshold, self.surrogate_slope)
            membrane = membrane - spikes * self.threshold  # soft reset
            logits_sum = logits_sum + self.fc2(spikes)
            spike_sum = spike_sum + spikes

        logits = logits_sum / self.timesteps
        if return_stats:
            return logits, {"hidden_firing_rate": spike_sum.mean() / self.timesteps}
        return logits


@torch.no_grad()
def convert_ann_to_snn(
    ann: ANN,
    calibration_loader,
    device: torch.device,
    timesteps: int = 32,
    encoding: str = "rate",
    percentile: float = 99.9,
) -> tuple[SNN, float]:
    """Convert ReLU activations to IF firing rates using data calibration."""
    ann.eval()
    activations = []
    for images, _ in calibration_loader:
        images = images.to(device).flatten(1)
        activations.append(torch.relu(ann.fc1(images)).flatten().cpu())
    values = torch.cat(activations)
    scale = torch.quantile(values, percentile / 100.0).clamp_min(1e-6).item()

    snn = SNN(
        hidden=ann.fc1.out_features,
        timesteps=timesteps,
        encoding=encoding,
        decay=1.0,
        threshold=1.0,
    ).to(device)
    # hidden firing rate approximates ReLU(fc1(x)) / scale
    snn.fc1.weight.copy_(ann.fc1.weight / scale)
    snn.fc1.bias.copy_(ann.fc1.bias / scale)
    # compensate for hidden normalization in the analog readout
    snn.fc2.weight.copy_(ann.fc2.weight * scale)
    snn.fc2.bias.copy_(ann.fc2.bias)
    return snn, scale
