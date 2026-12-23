# Skin Disease Detection — Modular ML Pipeline Template

A clean, runnable **Python ML workflow template** inspired by my 2026 B.Tech Final Year Project (*AI-Based Skin Disease Detection & Dermatology Recommendation System*, which achieved **92% reported accuracy** during project evaluation).

> **Important Disclaimer:** This starter repository uses **synthetic numerical features** so anyone can run and verify the training/evaluation structure with zero external packages. It is **not** a medical diagnostic tool and does not bundle patient imagery.

## What It Demonstrates
- Stratified train/test splitting (`src/pipeline.py`)
- Clean baseline classifier training & inference separation
- Full evaluation suite: **accuracy**, **confusion matrix**, **per-class precision / recall / F1**
- Structured JSON metrics export (`metrics.json`)

## Quick Start
```bash
python3 run_demo.py
```

## Extending With Your Real Dataset
1. Install optional ML stack: `pip install -r requirements.txt`
2. Replace `generate_synthetic_dataset()` with image loading / feature extraction (or PyTorch / TensorFlow transfer learning).
3. Keep the same `evaluate()` interface to log comparable confusion matrices across models.

*Built by [Rohit Marian](https://github.com/rohitmariyan951-cloud).*
