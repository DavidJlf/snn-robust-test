# MNIST SNN baselines

This repository contains three deliberately small, comparable baselines:

1. direct encoding + surrogate-gradient BP (LIF);
2. Bernoulli rate encoding + surrogate-gradient BP (LIF);
3. ReLU ANN to rate-based SNN conversion (IF).

All models use the same `784 -> 256 -> 10` topology. Pixels are kept in
`[0, 1]`, because rate encoding treats each pixel as a Bernoulli probability.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the three baselines

```bash
# 1. Direct encoding, trained by BPTT/surrogate gradient
python main.py train-snn --encoding direct --timesteps 8 --epochs 10

# 2. Bernoulli rate encoding, trained by BPTT/surrogate gradient
python main.py train-snn --encoding rate --timesteps 8 --epochs 10

# 3. Train ANN, then convert it to a rate-encoded IF network
python main.py train-ann --epochs 10
python main.py convert --ann-checkpoint runs/ann.pt --encoding rate --timesteps 32
```

Evaluate a saved checkpoint:

```bash
python main.py eval --checkpoint runs/snn_rate_bp_t8.pt
```

For a quick server smoke test, add `--epochs 1`. On a machine without CUDA,
pass `--device cpu`. If DataLoader multiprocessing is unavailable, pass
`--workers 0`.

## First experiment matrix

Run BP models with `--timesteps 4`, `8`, and `16`. Run conversion with `8`,
`16`, `32`, and `64`. Record clean accuracy and hidden firing rate printed by
the program. Conversion uses the first 5,000 training samples for activation
calibration and defaults to the 99.9th activation percentile.

The conversion model uses an analog accumulated readout. Its hidden layer is
a genuine IF spiking layer whose firing rate approximates the ANN's ReLU
activation. This avoids forcing signed class logits into non-negative output
spike counts.

## Run the complete comparison

Train all four baselines and write isolated model folders plus a summary CSV:

```bash
python benchmark.py --epochs 10 --bp-timesteps 8 --conversion-timesteps 32
```

Outputs are organized under `experiments/mnist_baselines/`:

```text
ann_relu/{checkpoint.pt,train.log,metrics.json}
snn_direct_bp_t8/{checkpoint.pt,train.log,metrics.json}
snn_rate_bp_t8/{checkpoint.pt,train.log,metrics.json}
snn_rate_converted_t32/{checkpoint.pt,conversion.log,metrics.json}
results.csv
run_config.json
```
