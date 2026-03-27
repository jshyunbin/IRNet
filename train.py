"""
train.py — Train ResNet-32 vs IRNet-32 on CIFAR-100 and compare.

Usage:
    python train.py --model resnet   # baseline
    python train.py --model irnet    # your hypothesis
    python train.py --model both     # run both sequentially and compare

Results are saved to ./results/<model>_run.json
"""

import argparse, json, time, os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision
import torchvision.transforms as T

from models import ResNet, IRNet

# ─────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────

CFG = dict(
    n            = 5,         # depth multiplier → ResNet-32 / IRNet-32
    num_classes  = 100,
    epochs       = 200,
    batch_size   = 128,
    lr           = 0.1,
    weight_decay = 5e-4,
    momentum     = 0.9,
    label_smooth = 0.1,
    seed         = 42,
    data_dir     = "./data",
    results_dir  = "./results",
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ─────────────────────────────────────────────
#  Data
# ─────────────────────────────────────────────

def get_loaders(batch_size, data_dir):
    mean = (0.5071, 0.4867, 0.4408)
    std  = (0.2675, 0.2565, 0.2761)

    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.AutoAugment(T.AutoAugmentPolicy.CIFAR10),  # free perf boost
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    val_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    train_ds = torchvision.datasets.CIFAR100(data_dir, train=True,
                                              download=True, transform=train_tf)
    val_ds   = torchvision.datasets.CIFAR100(data_dir, train=False,
                                              download=True, transform=val_tf)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = torch.utils.data.DataLoader(
        val_ds,   batch_size=256, shuffle=False,
        num_workers=4, pin_memory=True, persistent_workers=True)

    return train_loader, val_loader


# ─────────────────────────────────────────────
#  Training loop
# ─────────────────────────────────────────────

class LabelSmoothingCE(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits, targets):
        n_cls = logits.size(-1)
        log_p = torch.log_softmax(logits, dim=-1)
        # Smooth target distribution
        with torch.no_grad():
            smooth_dist = torch.full_like(log_p, self.smoothing / (n_cls - 1))
            smooth_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        return -(smooth_dist * log_p).sum(dim=-1).mean()


def accuracy(logits, targets, topk=(1, 5)):
    with torch.no_grad():
        maxk = max(topk)
        _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
        pred    = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))
        return [correct[:k].reshape(-1).float().mean().item() * 100 for k in topk]


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, top1_sum, top5_sum, n = 0., 0., 0., 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        t1, t5 = accuracy(logits, labels, topk=(1, 5))
        bs = imgs.size(0)
        total_loss += loss.item() * bs
        top1_sum   += t1 * bs
        top5_sum   += t5 * bs
        n          += bs

    return total_loss / n, top1_sum / n, top5_sum / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, top1_sum, top5_sum, n = 0., 0., 0., 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss   = criterion(logits, labels)

        t1, t5 = accuracy(logits, labels, topk=(1, 5))
        bs = imgs.size(0)
        total_loss += loss.item() * bs
        top1_sum   += t1 * bs
        top5_sum   += t5 * bs
        n          += bs

    return total_loss / n, top1_sum / n, top5_sum / n


def train_model(model_name, cfg):
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])

    print(f"\n{'='*60}")
    print(f"  Training {model_name.upper()} on CIFAR-100  |  device={DEVICE}")
    print(f"{'='*60}")

    # Build model
    if model_name == "resnet":
        model = ResNet(n=cfg["n"], num_classes=cfg["num_classes"])
    else:
        model = IRNet(n=cfg["n"],  num_classes=cfg["num_classes"])
    model = model.to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    # Data, loss, optimiser
    train_loader, val_loader = get_loaders(cfg["batch_size"], cfg["data_dir"])
    criterion  = LabelSmoothingCE(cfg["label_smooth"])
    optimizer  = optim.SGD(model.parameters(), lr=cfg["lr"],
                           momentum=cfg["momentum"],
                           weight_decay=cfg["weight_decay"],
                           nesterov=True)
    scheduler  = CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    history = []
    best_top1, best_epoch = 0., 0

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        tr_loss, tr_t1, tr_t5 = train_one_epoch(model, train_loader,
                                                  optimizer, criterion, DEVICE)
        va_loss, va_t1, va_t5 = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step()

        elapsed = time.time() - t0

        rec = dict(epoch=epoch,
                   tr_loss=round(tr_loss,4), tr_top1=round(tr_t1,2), tr_top5=round(tr_t5,2),
                   va_loss=round(va_loss,4), va_top1=round(va_t1,2), va_top5=round(va_t5,2),
                   lr=round(scheduler.get_last_lr()[0], 6),
                   secs=round(elapsed,1))
        history.append(rec)

        if va_t1 > best_top1:
            best_top1  = va_t1
            best_epoch = epoch
            torch.save(model.state_dict(),
                       f"{cfg['results_dir']}/{model_name}_best.pt")

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Ep {epoch:3d}/{cfg['epochs']} | "
                  f"train {tr_t1:.1f}% | val {va_t1:.1f}% (best {best_top1:.1f}% @{best_epoch}) | "
                  f"lr={rec['lr']:.4f} | {elapsed:.0f}s")

        # Also log α values for IRNet to watch them evolve
        if model_name == "irnet" and epoch % 20 == 0:
            alphas = [blk.input_scale.item()
                      for layer in [model.layer1, model.layer2, model.layer3]
                      for blk in layer.blocks]
            print(f"    α values: {[f'{a:.3f}' for a in alphas]}")

    result = dict(model=model_name, n_params=n_params,
                  best_top1=best_top1, best_epoch=best_epoch,
                  history=history)

    os.makedirs(cfg["results_dir"], exist_ok=True)
    with open(f"{cfg['results_dir']}/{model_name}_run.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n  ✓ {model_name} done — best val top-1: {best_top1:.2f}% at epoch {best_epoch}")
    return result


# ─────────────────────────────────────────────
#  Compare results
# ─────────────────────────────────────────────

def compare(res_resnet, res_irnet):
    delta = res_irnet["best_top1"] - res_resnet["best_top1"]
    print(f"\n{'='*60}")
    print(f"  COMPARISON")
    print(f"{'='*60}")
    print(f"  ResNet-32  : {res_resnet['best_top1']:.2f}%  (epoch {res_resnet['best_epoch']})")
    print(f"  IRNet-32   : {res_irnet['best_top1']:.2f}%  (epoch {res_irnet['best_epoch']})")
    print(f"  Δ          : {delta:+.2f}%")
    print(f"  Params     : ResNet {res_resnet['n_params']:,} | IRNet {res_irnet['n_params']:,}")
    if delta > 0.5:
        print("  → IRNet shows meaningful improvement. Hypothesis supported!")
    elif delta > 0:
        print("  → IRNet slightly better. Consider more ablations.")
    else:
        print("  → No clear gain yet. Try tuning α init or injection points.")
    print(f"{'='*60}\n")


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["resnet", "irnet", "both"],
                        default="both")
    parser.add_argument("--epochs", type=int, default=CFG["epochs"])
    parser.add_argument("--n",      type=int, default=CFG["n"],
                        help="depth multiplier (5=ResNet32, 9=ResNet56)")
    parser.add_argument("--data_dir", default=CFG["data_dir"])
    args = parser.parse_args()

    CFG["epochs"]   = args.epochs
    CFG["n"]        = args.n
    CFG["data_dir"] = args.data_dir

    if args.model == "both":
        r1 = train_model("resnet", CFG)
        r2 = train_model("irnet",  CFG)
        compare(r1, r2)
    else:
        train_model(args.model, CFG)
