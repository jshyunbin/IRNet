# IRNet Experiment — CIFAR-100

Validates the hypothesis that injecting the original input into **every** residual
block (inspired by Legendre basis structure) improves performance over a standard ResNet.

## Files

| File | Purpose |
|---|---|
| `models.py` | ResNet-32 baseline + IRNet-32 |
| `train.py` | Full training loop with logging |
| `plot_results.py` | Comparison curves after training |

## Setup

```bash
pip install torch torchvision matplotlib
```

## Run

```bash
# Train both and compare (recommended)
python train.py --model both

# Train individually
python train.py --model resnet
python train.py --model irnet

# Faster smoke test (20 epochs)
python train.py --model both --epochs 20

# Deeper network (ResNet-56 equivalent)
python train.py --model both --n 9

# Plot after training
python plot_results.py
```

## Architecture: What IRNet Does

```
Standard ResNet block:
  x ──→ [BN→Conv→BN→Conv] ──→ + ──→ out
  └──────────────────────────────┘

IRNet block:
  x  ──→ [BN→Conv→BN→Conv] ──→ + ──→ out
  └──────────────────────────────┘
  x0 ──→ [AdaptivePool → 1×1Conv → BN] ──→ × α ──┘
```

- `x0` is the **original RGB input** saved at the network entrance
- `α` (input_scale) is a **learnable per-block scalar**, initialised to 0.1
- The adaptive pool aligns `x0` spatially to the current feature map
- This mirrors how lower-order Legendre polynomials persist across all
  approximation levels — the network can always "look back" at the raw signal

## What to watch

- **Best val top-1**: primary metric
- **α values logged every 20 epochs**: do early layers learn larger α? 
  The Legendre analogy predicts lower-frequency (earlier) injections matter most.
- **Convergence speed**: does IRNet reach a given accuracy faster?
- **Parameter overhead**: IRNet adds one 1×1 conv + BN + scalar per block (~3% more params)

## Expected results on CIFAR-100 (ResNet-32 baseline)

| Model | Top-1 (reported literature) |
|---|---|
| ResNet-32 | ~69–71% |
| IRNet-32 | TBD (your experiment!) |

## Ablation ideas (next steps)

1. **Fixed α vs learned α** — remove the learnable scale, set α=0.5 fixed
2. **Injection at layer boundaries only** — instead of every block, inject only at the start of each stage (3 injections total)
3. **Input → every N blocks** — find the right injection frequency
4. **Spectral analysis** — use FFT on feature maps to verify low-frequency preservation
