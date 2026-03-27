"""
models.py — ResNet baseline vs IRNet (Input-Residual Network)

IRNet injects the original input into every residual block via a learned
projection. Motivation: analogous to Legendre basis expansion, where
lower-order (coarser) basis functions persist across all approximation
levels. The raw input acts as a "persistent low-frequency signal" that
each block can draw from directly.

Architecture:
  - Baseline : standard ResNet-20/32/56 for CIFAR-100
  - IRNet     : same depth, but each BasicBlock also receives a
                spatially-downsampled + channel-projected version of
                the original input x0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────
#  Shared primitives
# ─────────────────────────────────────────────

def conv3x3(in_ch, out_ch, stride=1):
    return nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)

def conv1x1(in_ch, out_ch, stride=1):
    return nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)


# ─────────────────────────────────────────────
#  Baseline ResNet
# ─────────────────────────────────────────────

class BasicBlock(nn.Module):
    """Standard pre-activation BasicBlock."""
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.bn1  = nn.BatchNorm2d(in_ch)
        self.conv1 = conv3x3(in_ch, out_ch, stride)
        self.bn2  = nn.BatchNorm2d(out_ch)
        self.conv2 = conv3x3(out_ch, out_ch)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                conv1x1(in_ch, out_ch, stride),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        out = out + self.shortcut(x)
        return out


class ResNet(nn.Module):
    """
    CIFAR ResNet.  n controls depth: total layers = 6n+2.
      n=3  → ResNet-20
      n=5  → ResNet-32
      n=9  → ResNet-56
    """
    def __init__(self, n=5, num_classes=100):
        super().__init__()
        self.in_ch = 16
        self.conv0 = conv3x3(3, 16)
        self.bn0   = nn.BatchNorm2d(16)

        self.layer1 = self._make_layer(16, n, stride=1)
        self.layer2 = self._make_layer(32, n, stride=2)
        self.layer3 = self._make_layer(64, n, stride=2)

        self.bn_out = nn.BatchNorm2d(64)
        self.fc     = nn.Linear(64, num_classes)

        self._init_weights()

    def _make_layer(self, out_ch, n, stride):
        layers = [BasicBlock(self.in_ch, out_ch, stride)]
        self.in_ch = out_ch
        for _ in range(n - 1):
            layers.append(BasicBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        out = F.relu(self.bn0(self.conv0(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.relu(self.bn_out(out))
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


# ─────────────────────────────────────────────
#  IRNet — Input-Residual Network
# ─────────────────────────────────────────────

class InputProjector(nn.Module):
    """
    Projects the original RGB input x0 into the feature space of a given
    block.  Uses an adaptive average pool to match spatial dims, then a
    1×1 conv to match channels.

    This is the "Legendre injection": x0 is the lowest-order basis that
    every block can always reference directly.
    """
    def __init__(self, in_ch=3, out_ch=16, spatial_stride=1):
        super().__init__()
        self.pool    = nn.AdaptiveAvgPool2d(None) if spatial_stride == 1 else None
        self.stride  = spatial_stride
        self.proj    = nn.Sequential(
            conv1x1(in_ch, out_ch),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x0, target_h, target_w):
        if x0.shape[-2] != target_h or x0.shape[-1] != target_w:
            x0 = F.adaptive_avg_pool2d(x0, (target_h, target_w))
        return self.proj(x0)


class IRBasicBlock(nn.Module):
    """
    BasicBlock that adds a projected version of the original input x0.

    out = F(x) + shortcut(x) + α * proj(x0)

    α (input_scale) is a learnable scalar initialised to a small value so
    training starts close to the standard ResNet regime and the network can
    gradually learn how much low-frequency signal to inject.
    """
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1, input_ch=3):
        super().__init__()
        self.bn1   = nn.BatchNorm2d(in_ch)
        self.conv1 = conv3x3(in_ch, out_ch, stride)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.conv2 = conv3x3(out_ch, out_ch)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                conv1x1(in_ch, out_ch, stride),
                nn.BatchNorm2d(out_ch),
            )

        # Input projection (the key IRNet addition)
        self.input_proj  = InputProjector(input_ch, out_ch)
        self.input_scale = nn.Parameter(torch.tensor(0.1))  # learnable α

    def forward(self, x, x0):
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        out = out + self.shortcut(x)

        # Inject original input, spatially aligned to current feature map
        h, w = out.shape[-2], out.shape[-1]
        x0_proj = self.input_proj(x0, h, w)
        out = out + self.input_scale * x0_proj

        return out


class IRLayer(nn.Module):
    """Wraps a sequence of IRBasicBlocks so we can pass x0 through."""
    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, x0):
        for blk in self.blocks:
            x = blk(x, x0)
        return x


class IRNet(nn.Module):
    """
    Input-Residual Network for CIFAR-100.
    Same depth convention as ResNet above (6n+2 layers).
    """
    def __init__(self, n=5, num_classes=100):
        super().__init__()
        self.in_ch = 16
        self.conv0 = conv3x3(3, 16)
        self.bn0   = nn.BatchNorm2d(16)

        self.layer1 = self._make_layer(16, n, stride=1)
        self.layer2 = self._make_layer(32, n, stride=2)
        self.layer3 = self._make_layer(64, n, stride=2)

        self.bn_out = nn.BatchNorm2d(64)
        self.fc     = nn.Linear(64, num_classes)

        self._init_weights()

    def _make_layer(self, out_ch, n, stride):
        blocks = [IRBasicBlock(self.in_ch, out_ch, stride, input_ch=3)]
        self.in_ch = out_ch
        for _ in range(n - 1):
            blocks.append(IRBasicBlock(out_ch, out_ch, stride=1, input_ch=3))
        return IRLayer(blocks)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        x0  = x                                      # save original input
        out = F.relu(self.bn0(self.conv0(x)))
        out = self.layer1(out, x0)
        out = self.layer2(out, x0)
        out = self.layer3(out, x0)
        out = F.relu(self.bn_out(out))
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


# ─────────────────────────────────────────────
#  Quick sanity check
# ─────────────────────────────────────────────

if __name__ == "__main__":
    x = torch.randn(4, 3, 32, 32)

    resnet = ResNet(n=5, num_classes=100)
    irnet  = IRNet(n=5,  num_classes=100)

    print(f"ResNet-32  params : {sum(p.numel() for p in resnet.parameters()):,}")
    print(f"IRNet-32   params : {sum(p.numel() for p in irnet.parameters()):,}")
    print(f"ResNet out shape  : {resnet(x).shape}")
    print(f"IRNet  out shape  : {irnet(x).shape}")

    # Print learned α values after one forward pass
    alphas = [blk.input_scale.item()
              for layer in [irnet.layer1, irnet.layer2, irnet.layer3]
              for blk in layer.blocks]
    print(f"Input scales (α)  : {[f'{a:.3f}' for a in alphas]}")
