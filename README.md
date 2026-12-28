# AI Image Forensics — Real vs. AI-Generated Image Detection & Explainability

Open-source **Computer Vision & Explainable AI** benchmark built with PyTorch, `timm`, and pure-PyTorch **Grad-CAM** on the **CIFAKE** dataset (`dragonintelligence/CIFAKE-image-dataset`, 120,000 images: real CIFAR-10 photos vs. Stable Diffusion v1.4 synthetic images).

## Project Structure
- `train_benchmark.py` — Reproducible training and evaluation across **ResNet-18 (CNN)**, **EfficientNet-B0 (CNN)**, and **ViT-Tiny (Vision Transformer)** on a balanced 4,000 train / 1,000 test split (Tesla T4 GPU).
- `explain_robustness.py` — Pure-PyTorch **Grad-CAM** heatmap visualizations plus a real-world **JPEG compression & Gaussian blur** robustness stress test.
- `requirements.txt` — Minimal reproducible dependencies (no paid APIs required).

## Verified Model Benchmark (CIFAKE — 1,000 Held-Out Test Images)

| Model | Accuracy (@0.5) | Accuracy (Opt Thr) | F1 Score | ROC-AUC | Train Time (T4) | Inference (ms/img) |
|---|---:|---:|---:|---:|---:|---:|
| **ResNet-18 (CNN)** | **0.949** | **0.951** | **0.9493** | **0.9829** | **21.8 s** | **1.00 ms** |
| ViT-Tiny (Transformer) | 0.934 | 0.937 | 0.9328 | 0.9799 | 23.7 s | 1.04 ms |
| EfficientNet-B0 (CNN) | 0.927 | 0.930 | 0.9274 | 0.9755 | 30.5 s | 1.70 ms |

**Key Finding:** On this 4,000-image subset of upscaled 32×32 images, **ResNet-18** outperformed both EfficientNet-B0 and ViT-Tiny across every metric while running fastest (`1.00 ms/img`), demonstrating the strength of convolutional inductive bias on smaller datasets.

## Forensics Robustness Stress Test (ResNet-18, 1,000 Test Images)

| Condition | Accuracy | F1 Score | ROC-AUC |
|---|---:|---:|---:|
| Clean (Original) | **0.949** | **0.9493** | **0.9829** |
| JPEG Q=70 | 0.942 | 0.9412 | 0.9821 |
| JPEG Q=40 | 0.851 | 0.8668 | 0.9634 |
| JPEG Q=20 | 0.823 | 0.8441 | 0.9431 |
| Gaussian Blur (r=1.0) | **0.609** | **0.7106** | **0.7909** |

**Forensics Insight:** Moderate JPEG compression (`Q=70`) barely degrades performance, while **Gaussian blur (`r=1.0`) causes a 34-point accuracy drop (`94.9% → 60.9%`)**. This confirms that the classifier relies heavily on subtle high-frequency texture artifacts removed by smoothing.

## Visual Results

&lt;img src=&quot;model_comparison.png&quot; alt=&quot;Model Comparison&quot; width=&quot;100%&quot; /&gt;

&lt;img src=&quot;gradcam_explanations.png&quot; alt=&quot;Grad-CAM Explainability&quot; width=&quot;100%&quot; /&gt;

&lt;img src=&quot;robustness_test.png&quot; alt=&quot;Robustness Stress Test&quot; width=&quot;100%&quot; /&gt;

## Run Locally or in Google Colab (Free T4 GPU)

```bash
pip install -r requirements.txt
python train_benchmark.py       # Trains 3 architectures, saves best_resnet18.pt & model_comparison.png
python explain_robustness.py    # Generates gradcam_explanations.png & robustness_test.png
```

## Limitations & Next Steps
- Evaluated on a 4,000/1,000 subset of CIFAKE (32×32 source resolution from Stable Diffusion v1.4).
- Next steps: train with **compression/blur data augmentation**, scale to the full 100k/20k split, and test cross-generator generalization on unseen generators (e.g., Midjourney / Flux / SDXL).

## Citation
- Bird, J. J., & Lotfi, A. (2023). *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images.* arXiv:2303.14126.
