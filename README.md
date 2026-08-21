# Image Defect Classification Engine — ResNet + ONNX Runtime

A production-oriented computer vision pipeline: transfer learning on a pre-trained ResNet18 to classify surface defects, with real-time data augmentation and export to ONNX Runtime for optimized, low-latency inference — the kind of pipeline used in industrial quality-control systems.

## What This Project Does

- Generates a synthetic "defect vs. normal" surface image dataset (600 images) using OpenCV — simulating a quality-control scenario with random scratches and spots
- Applies real-time data augmentation with **Albumentations** (horizontal flip, rotation, brightness/contrast, Gaussian noise)
- Performs **transfer learning**: loads a pre-trained ResNet18 (ImageNet weights), freezes all convolutional feature-extraction layers, and fine-tunes only the classification head (1,026 trainable parameters vs. 11M+ frozen)
- Exports the fine-tuned model to **ONNX** format and verifies the exported graph
- Benchmarks inference latency: **PyTorch vs. ONNX Runtime**
- Verifies numerical output fidelity between PyTorch and ONNX predictions

## Results

| Metric | Value |
|---|---|
| Test Accuracy | 99.17% |
| PyTorch inference time | ~25–36 ms |
| ONNX Runtime inference time | ~12 ms |
| **Speedup** | **~2–3x faster** with ONNX Runtime |
| Max output deviation (PyTorch vs ONNX) | 1.25e-6 (numerically identical) |

## Why Transfer Learning?

Rather than training a CNN from scratch (which needs large datasets and compute), transfer learning reuses a network already trained on 1.4M+ ImageNet images. Freezing the convolutional layers preserves their learned general-purpose visual features (edges, textures, shapes), while only the small classification head needs training for the new task — dramatically reducing both training time and data requirements.

## Why Export to ONNX?

Raw PyTorch training checkpoints are inefficient to serve in production. ONNX (Open Neural Network Exchange) is a cross-platform format that ONNX Runtime can execute with operator fusion and graph-level optimizations — collapsing multiple fine-grained operations (Conv, BatchNorm, ReLU) into fewer, optimized kernel calls, which is what drives the latency reduction measured here.

## Tech Stack

- PyTorch & TorchVision (model, transfer learning)
- Albumentations (data augmentation)
- OpenCV (synthetic image generation)
- ONNX & ONNX Runtime (export, optimized inference)

## Setup

```bash
pip install -r requirements.txt
python day8_defect_classifier.py
```

**Note:** On first run, PyTorch will download the ImageNet-pretrained ResNet18 weights (~45 MB) — this requires an internet connection.

## Output

The script prints the full pipeline: dataset generation, augmentation confirmation, transfer learning setup, training progress, test accuracy, ONNX export confirmation, and a latency benchmark comparing PyTorch vs. ONNX Runtime inference speed.

---

*Part of a self-driven 60-day AI/ML Engineering learning journey — Phase 2, Day 8: Computer Vision Foundations & Model Compilation.*
