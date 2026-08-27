"""
generate_signals.py
Generates a synthetic ECG-like signal dataset (Normal vs. Arrhythmia) for
the hybrid CNN+LSTM classifier.

IMPORTANT: These are synthetically generated waveforms built from
parametric heartbeat templates plus noise/irregularity — not real
clinical ECG recordings (e.g. not MIT-BIH data). They are designed to
have realistic-enough structure (QRS-like complexes, RR-interval
variability) to make the classification task meaningful for a portfolio
demonstration, while requiring no external medical dataset.
"""
import numpy as np

RNG = np.random.default_rng(123)
FS = 125          # samples per second
BEAT_LEN = 250    # 2-second window per sample
N_PER_CLASS = 1200


def qrs_template(length, amplitude=1.0, width=6):
    """A single synthetic heartbeat: P wave, QRS spike, T wave."""
    t = np.arange(length)
    center = length // 2
    p_wave = 0.15 * np.exp(-0.5 * ((t - (center - 20)) / 8) ** 2)
    qrs = amplitude * np.exp(-0.5 * ((t - center) / width) ** 2)
    t_wave = 0.25 * np.exp(-0.5 * ((t - (center + 25)) / 12) ** 2)
    return p_wave + qrs + t_wave


def make_normal_signal():
    sig = np.zeros(BEAT_LEN)
    rr = 45 + RNG.integers(-2, 3)  # fairly regular RR interval
    pos = 10
    while pos + 20 < BEAT_LEN:
        amp = 1.0 + RNG.normal(0, 0.03)
        beat = qrs_template(40, amplitude=amp)
        end = min(pos + 40, BEAT_LEN)
        sig[pos:end] += beat[: end - pos]
        pos += rr + RNG.integers(-1, 2)
    sig += RNG.normal(0, 0.015, size=BEAT_LEN)
    return sig


def make_arrhythmia_signal():
    """Irregular RR intervals, occasional premature/skipped beats, extra noise."""
    sig = np.zeros(BEAT_LEN)
    pos = 10
    while pos + 20 < BEAT_LEN:
        amp = 1.0 + RNG.normal(0, 0.12)
        beat = qrs_template(40, amplitude=amp, width=RNG.uniform(4, 9))
        end = min(pos + 40, BEAT_LEN)
        sig[pos:end] += beat[: end - pos]
        # irregular, sometimes premature, sometimes long-delayed next beat
        rr = RNG.choice([22, 30, 45, 60, 70], p=[0.2, 0.2, 0.25, 0.2, 0.15])
        pos += rr
    sig += RNG.normal(0, 0.05, size=BEAT_LEN)
    return sig


X, y = [], []
for _ in range(N_PER_CLASS):
    X.append(make_normal_signal())
    y.append(0)
for _ in range(N_PER_CLASS):
    X.append(make_arrhythmia_signal())
    y.append(1)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)

perm = RNG.permutation(len(X))
X, y = X[perm], y[perm]

np.save("data/signals.npy", X)
np.save("data/labels.npy", y)
print(f"Generated {len(X)} signals, shape {X.shape}. Classes: Normal={sum(y==0)}, Arrhythmia={sum(y==1)}")
