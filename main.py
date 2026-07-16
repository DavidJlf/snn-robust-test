from __future__ import annotations

import argparse
from pathlib import Path

import torch

from snn_mnist.data import make_loaders
from snn_mnist.engine import format_metrics, run_epoch, seed_everything
from snn_mnist.models import ANN, SNN, convert_ann_to_snn


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal MNIST SNN baselines")
    parser.add_argument("command", choices=["train-ann", "train-snn", "convert", "eval"])
    parser.add_argument("--encoding", choices=["direct", "rate"], default="direct")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--ann-checkpoint", type=Path, default=Path("runs/ann.pt"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--timesteps", type=int, default=8)
    parser.add_argument("--decay", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--percentile", type=float, default=99.9)
    return parser.parse_args()


def save_checkpoint(path: Path, model, kind: str, args, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": kind,
        "state_dict": model.state_dict(),
        "hidden": model.fc1.out_features,
        "timesteps": getattr(model, "timesteps", None),
        "encoding": getattr(model, "encoding", None),
        "decay": getattr(model, "decay", None),
        "seed": args.seed,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_model(path: Path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt["kind"] == "ann":
        model = ANN(ckpt["hidden"])
    else:
        model = SNN(
            hidden=ckpt["hidden"],
            timesteps=ckpt["timesteps"],
            encoding=ckpt["encoding"],
            decay=ckpt["decay"],
        )
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device), ckpt


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device)
    train_loader, test_loader, calibration_loader = make_loaders(
        args.data_dir, args.batch_size, args.workers
    )

    if args.command == "train-ann":
        model = ANN(args.hidden).to(device)
        default_output = Path("runs/ann.pt")
        kind = "ann"
    elif args.command == "train-snn":
        model = SNN(
            args.hidden, args.timesteps, args.encoding, args.decay
        ).to(device)
        default_output = Path(f"runs/snn_{args.encoding}_bp_t{args.timesteps}.pt")
        kind = "snn_bp"
    elif args.command == "convert":
        ann, ckpt = load_model(args.ann_checkpoint, device)
        if ckpt["kind"] != "ann":
            raise ValueError("--ann-checkpoint must contain an ANN")
        model, scale = convert_ann_to_snn(
            ann, calibration_loader, device, args.timesteps, args.encoding, args.percentile
        )
        metrics = run_epoch(model, test_loader, device)
        output = args.output or Path(f"runs/snn_{args.encoding}_converted_t{args.timesteps}.pt")
        save_checkpoint(output, model, "snn_converted", args, {"activation_scale": scale})
        print(f"converted scale={scale:.6f} test {format_metrics(metrics)} saved={output}")
        return
    else:
        if args.checkpoint is None:
            raise ValueError("eval requires --checkpoint")
        model, ckpt = load_model(args.checkpoint, device)
        metrics = run_epoch(model, test_loader, device)
        print(f"kind={ckpt['kind']} test {format_metrics(metrics)}")
        return

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_accuracy = -1.0
    output = args.output or default_output
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, device, optimizer)
        test_metrics = run_epoch(model, test_loader, device)
        print(
            f"epoch={epoch:02d} train {format_metrics(train_metrics)} "
            f"test {format_metrics(test_metrics)}"
        )
        if test_metrics["accuracy"] > best_accuracy:
            best_accuracy = test_metrics["accuracy"]
            save_checkpoint(output, model, kind, args, {"best_accuracy": best_accuracy})
    print(f"best_acc={100 * best_accuracy:.2f}% saved={output}")


if __name__ == "__main__":
    main()
