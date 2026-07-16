from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from main import load_model
from snn_mnist.attacks import averaged_logits, eot_pgd_linf
from snn_mnist.engine import seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Unified EOT-PGD evaluation")
    parser.add_argument("--experiment-dir", type=Path, default=Path("experiments/mnist_baselines"))
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--step-size", type=float, default=0.01)
    parser.add_argument("--eot-samples", type=int, default=5)
    parser.add_argument("--restarts", type=int, default=1)
    parser.add_argument("--attack-samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def epsilon_key(epsilon):
    return f"robust_accuracy_eps_{epsilon:g}".replace(".", "p")


def evaluate_model(model, loader, device, args):
    clean_correct = 0
    robust_correct = {epsilon: 0 for epsilon in args.epsilons}
    attack_success = {epsilon: 0 for epsilon in args.epsilons}
    total = 0
    for batch_index, (images, labels) in enumerate(loader, 1):
        images, labels = images.to(device), labels.to(device)
        with torch.no_grad():
            clean_logits = averaged_logits(model, images, args.eot_samples)
        clean_mask = clean_logits.argmax(1) == labels
        clean_correct += clean_mask.sum().item()
        total += labels.numel()

        for epsilon in args.epsilons:
            adversarial = eot_pgd_linf(
                model,
                images,
                labels,
                epsilon=epsilon,
                step_size=args.step_size,
                steps=args.steps,
                eot_samples=args.eot_samples,
                restarts=args.restarts,
            )
            with torch.no_grad():
                logits = averaged_logits(model, adversarial, args.eot_samples)
            robust_mask = logits.argmax(1) == labels
            robust_correct[epsilon] += robust_mask.sum().item()
            attack_success[epsilon] += (clean_mask & ~robust_mask).sum().item()
        print(f"  batch={batch_index}/{len(loader)}", flush=True)
    result = {"Attack-set Clean Accuracy (%)": 100 * clean_correct / total}
    for epsilon in args.epsilons:
        suffix = f"{epsilon:g}"
        result[f"Robust Accuracy @ eps={suffix} (%)"] = 100 * robust_correct[epsilon] / total
        result[f"ASR @ eps={suffix} (%)"] = 100 * attack_success[epsilon] / clean_correct
    return result


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device)
    test_set = datasets.MNIST(args.data_dir, train=False, download=True, transform=transforms.ToTensor())
    subset = Subset(test_set, range(min(args.attack_samples, len(test_set))))
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    csv_path = args.experiment_dir / "results.csv"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    for row in rows:
        checkpoint = args.experiment_dir / row["model"] / "checkpoint.pt"
        model, _ = load_model(checkpoint, device)
        print(f"attacking {row['model']}", flush=True)
        attack_result = evaluate_model(model, loader, device, args)
        row.update(attack_result)

    # Calibration details remain in the converted model's metrics.json. Keep
    # the comparison CSV rectangular and free of model-specific empty fields.
    summary_rows = []
    for row in rows:
        summary = {
            "Model": row["model"],
            "Family": row["family"],
            "Encoding": row["encoding"],
            "Training": row["training"],
            "Neuron": row["neuron"],
            "Timesteps": row["timesteps"],
            "Parameters": row["parameters"],
            "Clean Accuracy (%)": 100 * float(row["clean_accuracy"]),
            "Training/Conversion Time (s)": row["train_or_conversion_seconds"],
            "Inference Time (ms/sample)": row["inference_ms_per_sample"],
            **{key: value for key, value in row.items() if key.startswith("Attack-set ") or key.startswith("Robust ") or key.startswith("ASR ")},
            "Attack": "EOT-PGD-Linf",
            "Attack Samples": args.attack_samples,
            "Steps": args.steps,
            "Step Size": args.step_size,
            "EOT Samples": args.eot_samples,
            "Restarts": args.restarts,
        }
        summary_rows.append(summary)
    base_fields = list(summary_rows[0])
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=base_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(
            {key: ("N/A" if row.get(key, "") == "" else row.get(key)) for key in base_fields}
            for row in summary_rows
        )

    config = vars(args).copy()
    config["experiment_dir"] = str(config["experiment_dir"])
    (args.experiment_dir / "attack_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(f"updated {csv_path}", flush=True)


if __name__ == "__main__":
    main()
