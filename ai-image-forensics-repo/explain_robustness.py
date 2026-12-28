"""
explain_robustness.py — Pure-PyTorch Grad-CAM & JPEG/Blur Robustness Stress Test.

Loads best_resnet18.pt produced by train_benchmark.py and generates:
  1. gradcam_explanations.png (visual heatmaps for FAKE and REAL test images)
  2. robustness_test.png (accuracy & ROC-AUC under JPEG compression and Gaussian blur)
"""

from __future__ import annotations

import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from datasets import load_dataset
from PIL import Image, ImageFilter
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from train_benchmark import SEED, balanced_subset, get_transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SimpleGradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.acts = None
        self.grads = None
        self.fh = target_layer.register_forward_hook(self._save_act)
        self.bh = target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, _m, _inp, out):
        self.acts = out.detach()

    def _save_grad(self, _m, _grad_in, grad_out):
        self.grads = grad_out[0].detach()

    def generate(self, x_tensor: torch.Tensor):
        self.model.zero_grad()
        out = self.model(x_tensor)
        out.backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(128, 128), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, float(torch.sigmoid(out).item())

    def remove(self):
        self.fh.remove()
        self.bh.remove()


def apply_jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    rng = np.random.default_rng(SEED)
    raw = load_dataset("dragonintelligence/CIFAKE-image-dataset")
    _ = balanced_subset(raw["train"], 2000, rng)
    test_idx = balanced_subset(raw["test"], 500, rng)
    label_names = raw["train"].features["label"].names
    _, test_tf = get_transforms()

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(torch.load("best_resnet18.pt", map_location=device))
    model = model.to(device).eval()

    # Grad-CAM visualization
    cam_gen = SimpleGradCAM(model, model.layer4[-1])
    pick_fake = [i for i in test_idx if raw["test"][i]["label"] == 0][:2]
    pick_real = [i for i in test_idx if raw["test"][i]["label"] == 1][:2]
    samples = pick_fake + pick_real

    fig, axes = plt.subplots(4, 3, figsize=(9, 10))
    for row, idx in enumerate(samples):
        item = raw["test"][idx]
        img_rgb = item["image"].convert("RGB").resize((128, 128))
        x_in = test_tf(item["image"].convert("RGB")).unsqueeze(0).to(device)
        heatmap, prob_real = cam_gen.generate(x_in)
        pred_lbl = "REAL" if prob_real >= 0.5 else "FAKE"
        conf = prob_real if pred_lbl == "REAL" else (1.0 - prob_real)

        axes[row, 0].imshow(img_rgb)
        axes[row, 0].set_title(f"True: {label_names[item['label']]}", fontsize=9)
        axes[row, 1].imshow(heatmap, cmap="jet")
        axes[row, 1].set_title("Grad-CAM Heatmap", fontsize=9)
        axes[row, 2].imshow(img_rgb)
        axes[row, 2].imshow(heatmap, cmap="jet", alpha=0.45)
        axes[row, 2].set_title(f"Pred: {pred_lbl} ({conf*100:.1f}%)", fontsize=9)
        for c in range(3):
            axes[row, c].axis("off")

    cam_gen.remove()
    plt.suptitle("Grad-CAM Explainability — ResNet-18 Forensics Focus", fontsize=12)
    plt.tight_layout()
    plt.savefig("gradcam_explanations.png", dpi=150)

    # Robustness stress test
    def eval_corrupted(name: str, fn):
        probs, labels, batch_x, batch_y = [], [], [], []
        with torch.no_grad():
            for idx in test_idx:
                item = raw["test"][idx]
                batch_x.append(test_tf(fn(item["image"].convert("RGB"))))
                batch_y.append(int(item["label"]))
                if len(batch_x) == 64:
                    p = torch.sigmoid(model(torch.stack(batch_x).to(device))).cpu().numpy().ravel()
                    probs.extend(p)
                    labels.extend(batch_y)
                    batch_x, batch_y = [], []
            if batch_x:
                p = torch.sigmoid(model(torch.stack(batch_x).to(device))).cpu().numpy().ravel()
                probs.extend(p)
                labels.extend(batch_y)
        probs = np.array(probs)
        labels = np.array(labels)
        preds = (probs >= 0.5).astype(int)
        return {
            "Condition": name,
            "Accuracy": round(accuracy_score(labels, preds), 4),
            "F1": round(f1_score(labels, preds), 4),
            "ROC-AUC": round(roc_auc_score(labels, probs), 4),
        }

    rob_df = pd.DataFrame([
        eval_corrupted("Clean (Original)", lambda im: im),
        eval_corrupted("JPEG Q=70", lambda im: apply_jpeg(im, 70)),
        eval_corrupted("JPEG Q=40", lambda im: apply_jpeg(im, 40)),
        eval_corrupted("JPEG Q=20", lambda im: apply_jpeg(im, 20)),
        eval_corrupted("Gaussian Blur r=1.0", lambda im: im.filter(ImageFilter.GaussianBlur(radius=1.0))),
    ])
    print(rob_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(rob_df["Condition"], rob_df["Accuracy"], marker="o", lw=2.2, label="Accuracy")
    ax.plot(rob_df["Condition"], rob_df["ROC-AUC"], marker="s", lw=2.2, label="ROC-AUC")
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("ResNet-18 Robustness Under Social-Media Compression & Blur")
    ax.grid(alpha=0.25)
    ax.legend()
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("robustness_test.png", dpi=150)


if __name__ == "__main__":
    main()
