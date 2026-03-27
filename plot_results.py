"""
plot_results.py — Visualise training curves after the experiment.

Usage:
    python plot_results.py
    python plot_results.py --results_dir ./results
"""

import argparse, json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

def load(path):
    with open(path) as f:
        return json.load(f)

def plot(resnet_path, irnet_path, out_path="results/comparison.png"):
    r  = load(resnet_path)
    ir = load(irnet_path)

    epochs_r  = [h["epoch"]   for h in r["history"]]
    epochs_ir = [h["epoch"]   for h in ir["history"]]

    fig = plt.figure(figsize=(14, 5))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # ── Val top-1 ──
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(epochs_r,  [h["va_top1"] for h in r["history"]],  label="ResNet-32", lw=1.5)
    ax1.plot(epochs_ir, [h["va_top1"] for h in ir["history"]], label="IRNet-32",  lw=1.5)
    ax1.set_title("Val Top-1 Accuracy")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Top-1 (%)")
    ax1.legend(); ax1.grid(alpha=0.3)

    # ── Val top-5 ──
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(epochs_r,  [h["va_top5"] for h in r["history"]],  label="ResNet-32", lw=1.5)
    ax2.plot(epochs_ir, [h["va_top5"] for h in ir["history"]], label="IRNet-32",  lw=1.5)
    ax2.set_title("Val Top-5 Accuracy")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Top-5 (%)")
    ax2.legend(); ax2.grid(alpha=0.3)

    # ── Val loss ──
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(epochs_r,  [h["va_loss"] for h in r["history"]],  label="ResNet-32", lw=1.5)
    ax3.plot(epochs_ir, [h["va_loss"] for h in ir["history"]], label="IRNet-32",  lw=1.5)
    ax3.set_title("Val Loss")
    ax3.set_xlabel("Epoch"); ax3.set_ylabel("Loss")
    ax3.legend(); ax3.grid(alpha=0.3)

    # Annotate best points
    for ax, key in [(ax1, "va_top1"), (ax2, "va_top5")]:
        best_r  = max(r["history"],  key=lambda h: h[key])
        best_ir = max(ir["history"], key=lambda h: h[key])
        ax.annotate(f"{best_r[key]:.1f}%",  (best_r["epoch"],  best_r[key]),
                    textcoords="offset points", xytext=(4, -12), fontsize=8, color="C0")
        ax.annotate(f"{best_ir[key]:.1f}%", (best_ir["epoch"], best_ir[key]),
                    textcoords="offset points", xytext=(4,   4), fontsize=8, color="C1")

    delta = ir["best_top1"] - r["best_top1"]
    fig.suptitle(
        f"ResNet-32 vs IRNet-32 on CIFAR-100  |  "
        f"Best top-1: ResNet {r['best_top1']:.2f}%  |  IRNet {ir['best_top1']:.2f}%  |  Δ={delta:+.2f}%",
        fontsize=11, y=1.02
    )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {out_path}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()

    rd = Path(args.results_dir)
    plot(rd / "resnet_run.json", rd / "irnet_run.json",
         rd / "comparison.png")
