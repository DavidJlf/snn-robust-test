from __future__ import annotations

import torch
from torch.nn import functional as F


def averaged_logits(model, images: torch.Tensor, samples: int) -> torch.Tensor:
    return torch.stack([model(images) for _ in range(samples)]).mean(0)


def eot_pgd_linf(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    step_size: float,
    steps: int,
    eot_samples: int,
    restarts: int = 1,
) -> torch.Tensor:
    """Untargeted EOT-PGD under an L-infinity constraint in pixel space."""
    model.eval()
    best_adv = images.clone()
    best_loss = torch.full((images.shape[0],), -torch.inf, device=images.device)

    for _ in range(restarts):
        adv = images + torch.empty_like(images).uniform_(-epsilon, epsilon)
        adv = adv.clamp(0.0, 1.0)
        for _ in range(steps):
            adv.requires_grad_(True)
            loss = 0.0
            for _ in range(eot_samples):
                loss = loss + F.cross_entropy(model(adv), labels) / eot_samples
            gradient = torch.autograd.grad(loss, adv)[0]
            adv = adv.detach() + step_size * gradient.sign()
            adv = torch.max(torch.min(adv, images + epsilon), images - epsilon)
            adv = adv.clamp(0.0, 1.0)

        with torch.no_grad():
            losses = F.cross_entropy(
                averaged_logits(model, adv, eot_samples), labels, reduction="none"
            )
            replace = losses > best_loss
            best_loss[replace] = losses[replace]
            best_adv[replace] = adv[replace]
    return best_adv
