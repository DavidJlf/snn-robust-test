from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    total_rate = 0.0
    rate_batches = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            if hasattr(model, "timesteps"):
                logits, stats = model(images, return_stats=True)
                total_rate += float(stats["hidden_firing_rate"])
                rate_batches += 1
            else:
                logits = model(images)

            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            total_examples += labels.numel()
            total_loss += loss.item() * labels.numel()
            total_correct += (logits.argmax(1) == labels).sum().item()

    metrics = {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
    }
    if rate_batches:
        metrics["firing_rate"] = total_rate / rate_batches
    return metrics


def format_metrics(metrics: dict) -> str:
    text = f"loss={metrics['loss']:.4f} acc={100 * metrics['accuracy']:.2f}%"
    if "firing_rate" in metrics:
        text += f" firing_rate={metrics['firing_rate']:.4f}"
    return text
