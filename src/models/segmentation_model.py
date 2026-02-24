"""
segmentation_model.py
---------------------
Phase 5: U-Net Segmentation Model using segmentation-models-pytorch.

WHY U-Net?
  U-Net was originally designed for biomedical image segmentation where
  training data is scarce — exactly our situation (only 166 annotated images).
  It uses an encoder-decoder architecture with skip connections:

  Encoder (ResNet34) → compress image to features
  Decoder → expand features back to full resolution
  Skip connections → pass fine spatial details directly from encoder to decoder

  This allows the model to segment precise dump boundaries, not just classify.

WHY ResNet34 encoder?
  We reuse the same backbone as the classifier (Phase 4) for consistency and
  so the encoder starts with meaningful feature representations.

  Architecture: input [B, 3, 256, 256]
    → ResNet34 encoder (pretrained)
    → U-Net decoder with skip connections
    → [B, 1, 256, 256] binary mask (1=dump, 0=background)
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

from src.utils.config import DEVICE, SEG_ARCH, SEG_ENCODER, SEG_WEIGHTS


def get_segmentation_model(
    arch: str = SEG_ARCH,
    encoder: str = SEG_ENCODER,
    encoder_weights: str = SEG_WEIGHTS,
) -> nn.Module:
    """
    Build and return a U-Net model for binary segmentation.

    Args:
        arch            : 'Unet', 'UnetPlusPlus', 'FPN', 'DeepLabV3Plus'
        encoder         : backbone name ('resnet34', 'resnet50', etc.)
        encoder_weights : pretrained weights ('imagenet' or None)

    Returns:
        model on DEVICE with single-channel output (binary mask)
    """
    model = smp.Unet(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,                  # binary: dump or not
        activation=None,            # raw logits; sigmoid applied in loss/post-proc
    )

    model = model.to(DEVICE)

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Segmentation Model : {arch} + {encoder}")
    print(f"  Encoder Weights    : {encoder_weights}")
    print(f"  Device             : {DEVICE}")
    print(f"  Params             : {total:,} total | {trainable:,} trainable")
    return model
