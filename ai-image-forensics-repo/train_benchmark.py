"""
train_benchmark.py — Reproducible 3-architecture benchmark on CIFAKE.

Compares ResNet-18 (CNN), EfficientNet-B0 (CNN), and ViT-Tiny (Vision Transformer)
on a balanced 4,000 train / 1,000 test subset of dragonintelligence/CIFAKE-image-dataset.
"""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import timm
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve, confusion_matrix

SEED = 42
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CIFAKESubset(Dataset):
    def __init__(self, split, indices, transform):
        self.split = split
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        item = self.split[self.indices[i]]
        return self.transform(item["image"].convert("RGB")), float(item["label"])


def balanced_subset(hf_split, per_class: int, rng: np.random.Generator) -> list[int]:
    idx_0 = [i for i, y in enumerate(hf_split["label"]) if y == 0]
    idx_1 = [i for i, y in enumerate(hf_split["label"]) if y == 1]
    pick = np.concatenate([
        rng.choice(idx_0, size=per_class, replace=False),
        rng.choice(idx_1, size=per_class, replace=False),
    ])
    rng.shuffle(pick)
    return pick.tolist()


def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tf, test_tf


def train_and_eval(model_name, arch_builder, train_loader, test_loader, n_test, epochs=4, lr=3e-4):
    torch.manual_seed(SEED)
    model = arch_builder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    train_sec = time.time() - t0

    model.eval()
    probs, labels = [], []
    t_inf = time.time()
    with torch.no_grad():
        for x, y in test_loader:
            p = torch.sigmoid(model(x.to(device))).cpu().numpy().ravel()
            probs.extend(p)
            labels.extend(y.numpy())
    ms_per_img = (time.time() - t_inf) * 1000.0 / n_test

    probs = np.array(probs)
    labels = np.array(labels).astype(int)
    preds = (probs >= 0.5).astype(int)
    fpr, tpr, thrs = roc_curve(labels, probs)
    best_thr = float(thrs[np.argmax(tpr - fpr)])

    return {
        "name": model_name,
        "model": model,
        "acc": accuracy_score(labels, preds),
        "acc_opt": accuracy_score(labels, (probs >= best_thr).astype(int)),
        "best_thr": best_thr,
        "f1": f1_score(labels, preds),
        "auc": roc_auc_score(labels, probs),
        "train_s": train_sec,
        "ms_img": ms_per_img,
        "fpr": fpr,
        "tpr": tpr,
        "cm": confusion_matrix(labels, preds),
    }


def main():
    rng = np.random.default_rng(SEED)
    raw = load_dataset("dragonintelligence/CIFAKE-image-dataset")
    train_idx = balanced_subset(raw["train"], 2000, rng)
    test_idx = balanced_subset(raw["test"], 500, rng)
    train_tf, test_tf = get_transforms()

    train_loader = DataLoader(CIFAKESubset(raw["train"], train_idx, train_tf), batch_size=64, shuffle=True, num_workers=2)
    test_loader = DataLoader(CIFAKESubset(raw["test"], test_idx, test_tf), batch_size=64, shuffle=False, num_workers=2)

    def build_resnet():
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = nn.Linear(m.fc.in_features, 1)
        return m

    results = [
        train_and_eval("ResNet-18 (CNN)", build_resnet, train_loader, test_loader, len(test_idx), epochs=4, lr=3e-4),
        train_and_eval("EfficientNet-B0 (CNN)", lambda: timm.create_model("efficientnet_b0", pretrained=True, num_classes=1), train_loader, test_loader, len(test_idx), epochs=4, lr=3e-4),
        train_and_eval("ViT-Tiny (Transformer)", lambda: timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=1, img_size=128), train_loader, test_loader, len(test_idx), epochs=4, lr=1e-4),
    ]

    df = pd.DataFrame([{
        "Model": r["name"],
        "Acc (@0.5)": round(r["acc"], 4),
        "Acc (Opt Thr)": round(r["acc_opt"], 4),
        "Best Thr": round(r["best_thr"], 3),
        "F1": round(r["f1"], 4),
        "ROC-AUC": round(r["auc"], 4),
        "Train (s)": round(r["train_s"], 1),
        "Infer (ms/img)": round(r["ms_img"], 2),
    } for r in results])
    print(df.to_string(index=False))

    # Save best model weights
    best = max(results, key=lambda r: r["auc"])
    torch.save(best["model"].state_dict(), "best_resnet18.pt")
    print(f"\nSaved best model ({best['name']}, AUC={best['auc']:.4f}) -> best_resnet18.pt")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in results:
        ax1.plot(r["fpr"], r["tpr"], lw=2, label=f"{r['name']} (AUC={r['auc']:.4f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax1.set_title("ROC Curves — Real vs. AI-Generated")
    ax1.set_xlabel("False Positive Rate (FAKE called REAL)")
    ax1.set_ylabel("True Positive Rate (REAL detected)")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(alpha=0.25)

    x = np.arange(len(results))
    w = 0.25
    ax2.bar(x - w, [r["acc"] for r in results], w, label="Accuracy (@0.5)")
    ax2.bar(x, [r["f1"] for r in results], w, label="F1 Score")
    ax2.bar(x + w, [r["auc"] for r in results], w, label="ROC-AUC")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["name"].split(" (")[0] for r in results])
    ax2.set_ylim(0.85, 1.01)
    ax2.set_title("Model Benchmark on CIFAKE Test Set (1,000 imgs)")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150)


if __name__ == "__main__":
    main()
