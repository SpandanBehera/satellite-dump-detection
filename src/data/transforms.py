"""
transforms.py
-------------
Augmentation pipelines using Albumentations.

WHY Albumentations over torchvision transforms?
  - Albumentations applies the SAME random transform to both image AND mask
    simultaneously. This is critical for segmentation tasks — if you flip
    an image, the corresponding mask must be flipped identically.
  - It's also 5-50x faster than PIL-based transforms.

We define three pipelines:
  1. train_transforms  — heavy augmentation (random flips, rotations, colour jitter)
  2. val_transforms    — light (only resize + normalize, no randomness)
  3. test_transforms   — same as val
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.utils.config import IMAGE_SIZE, NORM_MEAN, NORM_STD

H, W = IMAGE_SIZE


def get_train_transforms() -> A.Compose:
    """
    Strong augmentations for training.

    Each transform is chosen deliberately for satellite imagery:
      - HorizontalFlip / VerticalFlip: dump sites look the same from any angle
      - RandomRotate90: aerial images have no canonical 'up'
      - RandomBrightnessContrast: cloud cover, sun angle variation
      - GaussNoise: sensor noise in satellite imagery
      - CoarseDropout: forces model to use context, not memorise textures

    WHY prob=0.5? Half the time apply, half the time don't — the model
    sees both augmented and natural-looking images during training.
    """
    return A.Compose([
        A.Resize(H, W),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2,
                                   contrast_limit=0.2, p=0.4),
        A.HueSaturationValue(hue_shift_limit=10,
                             sat_shift_limit=20,
                             val_shift_limit=10, p=0.3),
        A.GaussNoise(std_range=(0.04, 0.20), p=0.3),
        A.Blur(blur_limit=3, p=0.2),
        A.CoarseDropout(num_holes_range=(1, 8),
                        hole_height_range=(16, 32),
                        hole_width_range=(16, 32),
                        fill=0, p=0.2),
        A.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ToTensorV2(),          # HWC numpy → CHW torch.Tensor
    ])


def get_val_transforms() -> A.Compose:
    """
    Minimal transforms for validation and test sets.
    Only resize and normalize — NO random augmentation.

    WHY no augmentation here? We want consistent, reproducible measurements
    of model performance. Augmenting val images would make metrics noisy.
    """
    return A.Compose([
        A.Resize(H, W),
        A.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ToTensorV2(),
    ])


# Alias — test uses the same pipeline as val
get_test_transforms = get_val_transforms
