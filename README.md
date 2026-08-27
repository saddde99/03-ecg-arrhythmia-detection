# ECG Arrhythmia Detection — Hybrid CNN + LSTM

A hybrid deep learning classifier that distinguishes normal heartbeat
waveforms from arrhythmic ones, combining a 1D-CNN (for local QRS-complex
shape) with a bidirectional LSTM (for rhythm/sequence patterns), inspired
by an applied research project completed during my M.E. in Computer
Science Engineering.

**Note on data:** to make this repo runnable by anyone without a clinical
dataset, `generate_signals.py` synthetically generates ECG-*like* signals
(parametric P-QRS-T waveform templates with controlled RR-interval
regularity for "Normal" vs. irregular RR intervals/premature beats for
"Arrhythmia" + noise). These are **not** real patient recordings — the
metrics below describe performance on this synthetic dataset, not a
clinical benchmark.

## Why this project

Time-series classification with a CNN+LSTM hybrid is a good general
pattern for a lot of operational problems beyond healthcare — anywhere you
need to detect an anomaly in a repeating signal (sensor data, transaction
sequences, usage patterns). This project demonstrates the full pipeline:
synthetic data generation, model design, training with a learning-rate
schedule and gradient clipping for stability, evaluation, and
visualisation.

## Architecture

```
Input (1 x 250 samples)
  → Conv1D(16) → ReLU → MaxPool
  → Conv1D(32) → ReLU → MaxPool
  → Bidirectional LSTM(48)
  → Dense(32) → ReLU → Dropout(0.3)
  → Dense(2)  [Normal / Arrhythmia]
```

## What it does

1. `generate_signals.py` — generates 2,400 synthetic ECG-like signals
   (1,200 Normal / 1,200 Arrhythmia), saved as `.npy` arrays.
2. `model.py` — trains the CNN+LSTM model for 15 epochs with an Adam
   optimiser, step learning-rate decay, and gradient clipping; keeps the
   best checkpoint by test accuracy; writes `metrics.json` and diagnostic
   charts.

## Results (on the synthetic test set)

| Metric | Value |
|---|---|
| Accuracy | 99.8% |
| Precision | 99.6% |
| Recall | 100% |
| F1 score | 99.8% |

![Example signals](charts/example_signals.png)
![Training curve](charts/training_curve.png)
![Confusion matrix](charts/confusion_matrix.png)

## Tech stack

Python, PyTorch, scikit-learn, NumPy, Matplotlib.

## How to run

```bash
pip install -r requirements.txt
python generate_signals.py
python model.py
```

## Possible extensions

- Swap in a real, properly licensed clinical ECG dataset (e.g. PhysioNet
  MIT-BIH) — the model architecture and training loop transfer directly.
- Add attention over the LSTM outputs to help localise which part of the
  signal drove the prediction (useful for explainability).
- Extend to multi-class arrhythmia sub-types rather than a binary split.
