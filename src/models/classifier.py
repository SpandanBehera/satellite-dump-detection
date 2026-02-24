"""
classifier.py
-------------
Phase 4: Baseline Binary Classification Model using ResNet34.

WHY ResNet34?
  - 'Res' stands for Residual — skip connections allow gradients to flow
    easily during backpropagation, solving the vanishing gradient problem.
  - ResNet34 is the sweet spot: deep enough to learn complex aerial image
    features, small enough to train on CPU in reasonable time.
  - Pre-trained on ImageNet → already knows edges, textures, shapes.
    We fine-tune to recognise garbage dump patterns on top.

Architecture:
  ResNet34 backbone (pretrained)
       ↓
  Global Average Pooling → 512-dim vector
       ↓
  Dropout (0.5) → regularisation
       ↓
  Linear(512 → 1) → raw logit
       ↓
  BCEWithLogitsLoss → binary cross-entropy during training
  Sigmoid → probability in [0,1] during inference
"""

import torch
import torch.nn as nn
import torchvision.models as models

from src.utils.config import DEVICE


class DumpClassifier(nn.Module):
    """
    Binary classifier: dump (1) vs no-dump (0).

    Args:
        backbone  : name of torchvision model ('resnet34', 'resnet50', …)
        pretrained: load ImageNet weights (True = transfer learning)
        dropout   : dropout probability before the final layer
    """

    def __init__(self, backbone: str = "resnet34",
                 pretrained: bool = True,
                 dropout: float = 0.5,
                 freeze_layers: int = 6):
        """
        Args:
            freeze_layers : number of top-level ResNet children to freeze.
                            ResNet34 has 10 children total:
                              [conv1, bn1, relu, maxpool, layer1, layer2,
                               layer3, layer4, avgpool, fc]
                            freeze_layers=6 → freezes conv1 through layer2,
                            trains layer3, layer4, and fc.
                            This is ideal for small datasets.
        """
        super().__init__()

        # ── Load pretrained backbone ───────────────────────────────────────
        weights = "IMAGENET1K_V1" if pretrained else None
        if backbone == "resnet34":
            self.base = models.resnet34(weights=weights)
        elif backbone == "resnet50":
            self.base = models.resnet50(weights=weights)
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # ── Freeze early layers ────────────────────────────────────────────
        # WHY? Early ResNet layers detect low-level features (edges, colours)
        # that are universal — no need to re-learn on 83 training images.
        # Only layer3, layer4, and fc need satellite-specific fine-tuning.
        if freeze_layers > 0:
            children = list(self.base.children())
            for child in children[:freeze_layers]:
                for param in child.parameters():
                    param.requires_grad = False

        # ── Replace the final fully-connected layer ────────────────────────
        in_features = self.base.fc.in_features   # 512 for ResNet34
        self.base.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1)            # raw logit (no sigmoid here)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : batch of images [B, 3, H, W]
        Returns:
            logits : raw scores [B, 1]
                     Apply sigmoid to get probabilities.
                     BCEWithLogitsLoss handles sigmoid internally.
        """
        return self.base(x)


def get_classifier(backbone: str = "resnet34",
                   pretrained: bool = True,
                   freeze_layers: int = 6) -> nn.Module:
    """
    Factory function — creates model and moves it to the configured device.
    freeze_layers=6 freezes conv1–layer2, trains only layer3/layer4/fc.
    """
    model = DumpClassifier(backbone=backbone, pretrained=pretrained,
                           freeze_layers=freeze_layers)
    model = model.to(DEVICE)
    print(f"  Model    : {backbone}  (frozen first {freeze_layers} children)")
    print(f"  Device   : {DEVICE}")
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen    = total - trainable
    print(f"  Params   : {total:,} total | {trainable:,} trainable | {frozen:,} frozen")
    return model
