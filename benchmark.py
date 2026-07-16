from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from snn_mnist.data import make_loaders
from snn_mnist.engine import format_metrics, run_epoch, seed_everything
from snn_mnist.models import ANN, SNN, convert_ann_to_snn


def parse_args():
    parser = argparse.ArgumentParser(description="Train and compare all MNIST baselines")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/mnist_baselines"))
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--bp-timesteps", type=int, default=8)
    parser.add_argument("--conversion-timesteps", type=int, default=32)
    parser.add_argument("--decay", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval-repeats", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--percentile", type=float, default=99.9)
    return parser.parse_args()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def save_model(path, model, metadata):
    torch.save({"state_dict": model.state_dict(), **metadata}, path)


def evaluate_repeated(model, loader, device, repeats):
    accuracies, losses, firing_rates, durations = [], [], [], []
    for _ in range(repeats):
        sync(device)
        start = time.perf_counter()
        metrics = run_epoch(model, loader, device)
        sync(device)
        durations.append(time.perf_counter() - start)
        accuracies.append(metrics["accuracy"])
        losses.append(metrics["loss"])
        if "firing_rate" in metrics:
            firing_rates.append(metrics["firing_rate"])
    samples = len(loader.dataset)
    return {
        "clean_accuracy": float(np.mean(accuracies)),
        "clean_accuracy_std": float(np.std(accuracies)),
        "test_loss": float(np.mean(losses)),
        "inference_seconds": float(np.mean(durations)),
        "inference_ms_per_sample": float(1000 * np.mean(durations) / samples),
        "firing_rate": float(np.mean(firing_rates)) if firing_rates else None,
    }


def train_model(name, model, train_loader, test_loader, device, args, metadata):
    run_dir = args.output_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start = time.perf_counter()

    with log_path.open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            train_metrics = run_epoch(model, train_loader, device, optimizer)
            test_metrics = run_epoch(model, test_loader, device)
            line = (
                f"epoch={epoch:02d} train {format_metrics(train_metrics)} "
                f"test {format_metrics(test_metrics)}"
            )
            print(f"[{name}] {line}", flush=True)
            log.write(line + "\n")
            log.flush()
    sync(device)
    train_seconds = time.perf_counter() - start
    result = evaluate_repeated(model, test_loader, device, args.eval_repeats)
    result.update(metadata)
    result.update(
        model=name,
        train_or_conversion_seconds=train_seconds,
        parameters=parameter_count(model),
        epochs=args.epochs,
        seed=args.seed,
    )
    checkpoint_metadata = {
        **metadata,
        "kind": "ann" if metadata["family"] == "ANN" else "snn_bp",
        "hidden": model.fc1.out_features,
        "decay": getattr(model, "decay", None),
    }
    save_model(run_dir / "checkpoint.pt", model, checkpoint_metadata)
    (run_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result


def convert_model(ann, calibration_loader, test_loader, device, args):
    name = "snn_rate_converted_t32"
    # Keep the folder name accurate if the CLI changes T.
    name = f"snn_rate_converted_t{args.conversion_timesteps}"
    run_dir = args.output_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    model, scale = convert_ann_to_snn(
        ann,
        calibration_loader,
        device,
        timesteps=args.conversion_timesteps,
        encoding="rate",
        percentile=args.percentile,
    )
    sync(device)
    conversion_seconds = time.perf_counter() - start
    result = evaluate_repeated(model, test_loader, device, args.eval_repeats)
    metadata = {
        "model": name,
        "family": "SNN",
        "encoding": "rate",
        "training": "ANN-to-SNN conversion",
        "neuron": "IF",
        "timesteps": args.conversion_timesteps,
        "epochs": 0,
        "seed": args.seed,
        "parameters": parameter_count(model),
        "train_or_conversion_seconds": conversion_seconds,
        "activation_percentile": args.percentile,
        "activation_scale": scale,
    }
    result.update(metadata)
    save_model(
        run_dir / "checkpoint.pt",
        model,
        {
            **metadata,
            "kind": "snn_converted",
            "hidden": model.fc1.out_features,
            "decay": model.decay,
        },
    )
    log_line = (
        f"activation_percentile={args.percentile} activation_scale={scale:.6f} "
        f"test_acc={100 * result['clean_accuracy']:.2f}%"
    )
    (run_dir / "conversion.log").write_text(log_line + "\n", encoding="utf-8")
    (run_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[{name}] {log_line}", flush=True)
    return result


def write_csv(path, rows):
    preferred = [
        "model", "family", "encoding", "training", "neuron", "timesteps",
        "epochs", "parameters", "seed", "clean_accuracy", "clean_accuracy_std",
        "test_loss", "firing_rate", "train_or_conversion_seconds",
        "inference_seconds", "inference_ms_per_sample",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=preferred, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(
            {key: ("N/A" if row.get(key) is None else row.get(key)) for key in preferred}
            for row in rows
        )


def main():
    args = parse_args()
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    train_loader, test_loader, calibration_loader = make_loaders(
        args.data_dir, args.batch_size, args.workers
    )
    rows = []

    ann = ANN(args.hidden).to(device)
    rows.append(train_model(
        "ann_relu",
        ann,
        train_loader,
        test_loader,
        device,
        args,
        {"family": "ANN", "encoding": "none", "training": "BP", "neuron": "ReLU", "timesteps": 1},
    ))

    direct = SNN(args.hidden, args.bp_timesteps, "direct", args.decay).to(device)
    rows.append(train_model(
        f"snn_direct_bp_t{args.bp_timesteps}",
        direct,
        train_loader,
        test_loader,
        device,
        args,
        {"family": "SNN", "encoding": "direct", "training": "surrogate BP", "neuron": "LIF", "timesteps": args.bp_timesteps},
    ))

    rate = SNN(args.hidden, args.bp_timesteps, "rate", args.decay).to(device)
    rows.append(train_model(
        f"snn_rate_bp_t{args.bp_timesteps}",
        rate,
        train_loader,
        test_loader,
        device,
        args,
        {"family": "SNN", "encoding": "rate", "training": "surrogate BP", "neuron": "LIF", "timesteps": args.bp_timesteps},
    ))

    rows.append(convert_model(ann, calibration_loader, test_loader, device, args))
    write_csv(args.output_dir / "results.csv", rows)
    (args.output_dir / "run_config.json").write_text(
        json.dumps(vars(args), indent=2, default=str), encoding="utf-8"
    )
    print(f"Results: {args.output_dir / 'results.csv'}", flush=True)


if __name__ == "__main__":
    main()
