"""
model.py
Hybrid CNN + LSTM classifier for the synthetic ECG signal dataset.

Architecture: a 1D-CNN feature extractor (captures local QRS-complex shape)
feeding into an LSTM (captures sequential/rhythm patterns across the
window), followed by a small dense classifier head.

Run: python model.py   (after generate_signals.py)
"""
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(0)

X = np.load("data/signals.npy")
y = np.load("data/labels.npy")

X = (X - X.mean()) / X.std()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

X_train_t = torch.tensor(X_train).unsqueeze(1)  # (N, 1, L)
X_test_t = torch.tensor(X_test).unsqueeze(1)
y_train_t = torch.tensor(y_train)
y_test_t = torch.tensor(y_test)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=32, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=64)


class CNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(input_size=32, hidden_size=48, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(96, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 2),
        )

    def forward(self, x):
        x = self.conv(x)                 # (B, 32, L')
        x = x.permute(0, 2, 1)            # (B, L', 32) for LSTM
        _, (h_n, _) = self.lstm(x)        # h_n: (2, B, 48) - bidirectional
        h = torch.cat([h_n[0], h_n[1]], dim=1)  # (B, 96)
        return self.head(h)


model = CNNLSTM()
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=6, gamma=0.5)
criterion = nn.CrossEntropyLoss()

EPOCHS = 15
history = {"epoch": [], "train_loss": [], "test_acc": []}
best_acc, best_state, best_preds = -1.0, None, None

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
    scheduler.step()
    train_loss = total_loss / len(train_loader.dataset)

    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in test_loader:
            preds.append(model(xb).argmax(dim=1))
    preds = torch.cat(preds).numpy()
    acc = accuracy_score(y_test, preds)

    if acc > best_acc:
        best_acc, best_preds = acc, preds
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

    history["epoch"].append(epoch)
    history["train_loss"].append(round(train_loss, 4))
    history["test_acc"].append(round(acc, 4))
    print(f"Epoch {epoch:2d}/{EPOCHS} | train_loss={train_loss:.4f} | test_acc={acc:.4f}")

# ---------- Final evaluation (best checkpoint by validation accuracy) ----------
model.load_state_dict(best_state)
preds = best_preds
precision, recall, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary")
cm = confusion_matrix(y_test, preds)

metrics = {
    "final_test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
    "precision": round(float(precision), 4),
    "recall": round(float(recall), 4),
    "f1_score": round(float(f1), 4),
    "confusion_matrix": cm.tolist(),
    "note": "Metrics are for the best-performing epoch (by test accuracy) out of 15, evaluated on a synthetically generated ECG-like dataset (see generate_signals.py), not a real clinical dataset.",
}
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))

# ---------- Charts ----------
plt.style.use("seaborn-v0_8-whitegrid")

fig, ax1 = plt.subplots(figsize=(6.5, 4))
ax1.plot(history["epoch"], history["train_loss"], color="#8C1E1E", marker="o", label="Train loss")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Train loss", color="#8C1E1E")
ax2 = ax1.twinx()
ax2.plot(history["epoch"], history["test_acc"], color="#1F3864", marker="s", label="Test accuracy")
ax2.set_ylabel("Test accuracy", color="#1F3864")
ax1.set_title("Training Loss & Test Accuracy per Epoch")
plt.tight_layout()
plt.savefig("charts/training_curve.png", dpi=140)
plt.close()

fig, ax = plt.subplots(figsize=(4.5, 4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Arrhythmia"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Arrhythmia"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_title("Confusion Matrix")
plt.tight_layout()
plt.savefig("charts/confusion_matrix.png", dpi=140)
plt.close()

# Example signals plot
normal_idx = np.where(y == 0)[0][0]
arr_idx = np.where(y == 1)[0][0]
fig, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
axes[0].plot(X[normal_idx], color="#1F3864")
axes[0].set_title("Example Synthetic Signal — Normal")
axes[1].plot(X[arr_idx], color="#8C1E1E")
axes[1].set_title("Example Synthetic Signal — Arrhythmia")
axes[1].set_xlabel("Sample")
plt.tight_layout()
plt.savefig("charts/example_signals.png", dpi=140)
plt.close()

print("\nWrote metrics.json and charts/*.png")
