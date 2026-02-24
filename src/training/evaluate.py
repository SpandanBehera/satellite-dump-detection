"""
evaluate.py
-----------
Phase 6: Comprehensive Evaluation Report

Generates:
  1. Classification metrics + confusion matrix heatmap
  2. ROC curve with AUC score
  3. Segmentation predictions grid
  4. Printed summary table for the research report

Run from project root:
    conda activate dump_detect
    python src/training/evaluate.py
"""

import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (confusion_matrix, roc_curve, auc,
                             classification_report)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.data.dataset          import get_clf_dataloaders, load_records, AerialWasteDataset
from src.data.transforms       import get_val_transforms
from src.models.classifier     import get_classifier
from src.models.segmentation_model import get_segmentation_model
from src.training.train_segmentation import get_seg_splits
from src.training.metrics      import batch_iou, batch_dice
from src.utils.config          import DEVICE, CHECKPOINT_DIR

EVAL_DIR = os.path.join(CHECKPOINT_DIR, "evaluation")
os.makedirs(EVAL_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════
# Classification Evaluation
# ══════════════════════════════════════════════════════════════════════════
def evaluate_classifier():
    print("\n[CLF] Loading classifier ...")
    _, _, test_loader = get_clf_dataloaders()

    model = get_classifier(pretrained=False, freeze_layers=0)
    ckpt  = os.path.join(CHECKPOINT_DIR, "best_classifier.pt")
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    model.eval()

    all_labels, all_probs, all_preds = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(DEVICE))
            probs  = torch.sigmoid(logits).cpu().squeeze(1)
            preds  = (probs >= 0.5).int().tolist()
            all_probs.extend(probs.tolist())
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    labels_arr = np.array(all_labels)
    probs_arr  = np.array(all_probs)
    preds_arr  = np.array(all_preds)

    # ── Confusion matrix ───────────────────────────────────────────────────
    cm = confusion_matrix(labels_arr, preds_arr)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Dump", "Dump"],
                yticklabels=["No Dump", "Dump"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Classifier", fontweight="bold")
    plt.tight_layout()
    cm_path = os.path.join(EVAL_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=90, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] {cm_path}")

    # ── ROC curve ──────────────────────────────────────────────────────────
    fpr, tpr, _ = roc_curve(labels_arr, probs_arr)
    roc_auc     = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="#e74c3c", lw=2,
            label=f"ROC (AUC = {roc_auc:.3f})")
    ax.plot([0,1],[0,1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Dump Classifier", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_path = os.path.join(EVAL_DIR, "roc_curve.png")
    plt.savefig(roc_path, dpi=90, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] {roc_path}")

    print("\n  Classification Report:")
    print(classification_report(labels_arr, preds_arr,
                                target_names=["No Dump", "Dump"],
                                zero_division=0))
    print(f"  ROC-AUC : {roc_auc:.4f}")

    return {
        "accuracy":  float((preds_arr == labels_arr).mean()),
        "roc_auc":   float(roc_auc),
        "tp": int(cm[1,1]), "fp": int(cm[0,1]),
        "tn": int(cm[0,0]), "fn": int(cm[1,0]),
    }


# ══════════════════════════════════════════════════════════════════════════
# Segmentation Evaluation
# ══════════════════════════════════════════════════════════════════════════
def evaluate_segmentation():
    print("\n[SEG] Loading segmentation model ...")
    _, _, test_recs = get_seg_splits()
    test_ds = AerialWasteDataset(test_recs, mode="seg",
                                 transform=get_val_transforms())

    model = get_segmentation_model()
    ckpt  = os.path.join(CHECKPOINT_DIR, "best_segmentation.pt")
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    model.eval()

    ious, dices = [], []
    with torch.no_grad():
        for i in range(len(test_ds)):
            img_t, mask_t = test_ds[i]
            logit = model(img_t.unsqueeze(0).to(DEVICE))
            ious.append(batch_iou(logit,  mask_t.unsqueeze(0).to(DEVICE)))
            dices.append(batch_dice(logit, mask_t.unsqueeze(0).to(DEVICE)))

    mean_iou  = float(np.mean(ious))
    mean_dice = float(np.mean(dices))
    print(f"  Mean IoU  : {mean_iou:.4f}")
    print(f"  Mean Dice : {mean_dice:.4f}")
    return {"mean_iou": mean_iou, "mean_dice": mean_dice}


# ══════════════════════════════════════════════════════════════════════════
# Summary Table
# ══════════════════════════════════════════════════════════════════════════
def print_summary(clf_results: dict, seg_results: dict):
    print("\n" + "=" * 60)
    print("  FINAL RESULTS SUMMARY — For Research Report")
    print("=" * 60)

    recall = clf_results["tp"] / max(clf_results["tp"] + clf_results["fn"], 1)
    prec   = clf_results["tp"] / max(clf_results["tp"] + clf_results["fp"], 1)
    f1     = 2 * prec * recall / max(prec + recall, 1e-8)

    print(f"\n  Phase 4 — Classification (ResNet34)")
    print(f"    Accuracy  : {clf_results['accuracy']:.4f}")
    print(f"    Precision : {prec:.4f}")
    print(f"    Recall    : {recall:.4f}  ← primary metric")
    print(f"    F1-Score  : {f1:.4f}")
    print(f"    ROC-AUC   : {clf_results['roc_auc']:.4f}")
    print(f"    Dumps found: {clf_results['tp']}/{clf_results['tp']+clf_results['fn']}")

    print(f"\n  Phase 5 — Segmentation (U-Net)")
    print(f"    Mean IoU  : {seg_results['mean_iou']:.4f}")
    print(f"    Mean Dice : {seg_results['mean_dice']:.4f}")
    print(f"    Note: trained on 18 images (data-limited baseline)")

    # Save as JSON for webapp
    summary = {"classification": {
                    "accuracy": clf_results["accuracy"],
                    "precision": round(prec, 4),
                    "recall": round(recall, 4),
                    "f1": round(f1, 4),
                    "roc_auc": clf_results["roc_auc"],
               },
               "segmentation": seg_results}
    json_path = os.path.join(EVAL_DIR, "results_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  [SAVED] {json_path}")
    print("=" * 60)


if __name__ == "__main__":
    print("\n" + "█" * 60)
    print("  Phase 6: Comprehensive Evaluation")
    print("█" * 60)
    clf_r = evaluate_classifier()
    seg_r = evaluate_segmentation()
    print_summary(clf_r, seg_r)
    print("\n  Outputs saved to:", EVAL_DIR)
