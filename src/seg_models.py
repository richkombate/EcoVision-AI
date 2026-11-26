"""Modèle 4 — Architectures de segmentation sémantique PyTorch.

* ``UNet`` : U-Net léger (encodeur-décodeur avec connexions de saut), entraînable sur CPU/GPU.
* ``deeplabv3`` : DeepLabV3 + backbone MobileNetV3-Large (torchvision), backbone
  pré-entraîné ImageNet en option.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """U-Net léger. ``base`` canaux au premier niveau, doublés à chaque descente."""

    def __init__(self, in_channels: int = 3, num_classes: int = 6, base: int = 16, depth: int = 4):
        super().__init__()
        chs = [base * 2**i for i in range(depth + 1)]
        self.inc = DoubleConv(in_channels, chs[0])
        self.downs = nn.ModuleList([DoubleConv(chs[i], chs[i + 1], dropout=0.1 if i == depth - 1 else 0.0)
                                    for i in range(depth)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2) for i in reversed(range(depth))])
        self.up_convs = nn.ModuleList([DoubleConv(chs[i] * 2, chs[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chs[0], num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.inc(x)]
        for down in self.downs:
            skips.append(down(F.max_pool2d(skips[-1], 2)))
        y = skips.pop()
        for up, conv in zip(self.ups, self.up_convs):
            y = up(y)
            skip = skips.pop()
            if y.shape[-2:] != skip.shape[-2:]:  # tailles impaires
                y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = conv(torch.cat([skip, y], dim=1))
        return self.head(y)


class DeepLabWrapper(nn.Module):
    """Renvoie directement le tenseur de logits (au lieu du dict torchvision)."""

    def __init__(self, num_classes: int, pretrained_backbone: bool = True):
        super().__init__()
        from torchvision.models import MobileNet_V3_Large_Weights
        from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

        wb = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        self.net = deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=wb, num_classes=num_classes,
                                                aux_loss=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)["out"]


def build_seg_model(arch: str = "unet", num_classes: int = 6, base_channels: int = 16,
                    pretrained_backbone: bool = False) -> nn.Module:
    arch = arch.lower()
    if arch == "unet":
        return UNet(3, num_classes, base_channels)
    if arch in ("deeplabv3", "deeplab"):
        return DeepLabWrapper(num_classes, pretrained_backbone)
    raise ValueError(f"Architecture inconnue : {arch}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
