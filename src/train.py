import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.preprocess import batch_preprocess
from src.model import LandCoverCNN

CLASSES = ["Forest", "Water", "Urban", "Agriculture", "Barren", "Wetland"]


def generate_synthetic_sentinel_data(num_samples: int = 600):
    """Generates synthetic 4-band (R, G, B, NIR) tiles with distinct spectral signatures."""
    rng = np.random.default_rng(42)
    tiles = rng.uniform(0.0, 0.3, size=(num_samples, 64, 64, 4)).astype(np.float32)
    labels = rng.integers(0, len(CLASSES), size=(num_samples,))

    for idx, label in enumerate(labels):
        band = label % 4
        tiles[idx, :, :, band] += 0.65
        if label >= 4:
            tiles[idx, :, :, (band + 1) % 4] += 0.45

    return tiles, labels


def train_and_evaluate(epochs: int = 8, batch_size: int = 32):
    raw_tiles, labels = generate_synthetic_sentinel_data(600)
    processed_tiles = batch_preprocess(raw_tiles, target_size=(64, 64))

    split = int(0.8 * len(processed_tiles))
    train_ds = TensorDataset(torch.tensor(processed_tiles[:split]), torch.tensor(labels[:split], dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(processed_tiles[split:]), torch.tensor(labels[split:], dtype=torch.long))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = LandCoverCNN(in_channels=4, num_classes=len(CLASSES))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        history.append(running_loss / len(train_loader))

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in val_loader:
            preds = model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)

    acc = (correct / total) * 100
    torch.save(model.state_dict(), "landcover_cnn.pt")

    os.makedirs("docs", exist_ok=True)
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, epochs + 1), history, marker="o", color="#16a34a", linewidth=2)
    plt.title(f"LandCoverCNN Training Loss (Val Accuracy: {acc:.1f}%)")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("docs/training_curve.png")
    plt.close()

    print(f"Validation Accuracy across {len(CLASSES)} terrain classes: {acc:.2f}%")
    return acc


if __name__ == "__main__":
    train_and_evaluate()
