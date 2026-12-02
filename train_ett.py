import sys
import os
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from benchmarks.profile_cpu import TimeSeriesCrossForecaster


class ETTDataset(Dataset):
    def __init__(self, csv_path: str, seq_len: int = 1024, pred_len: int = 96, split: str = "train"):
        df = pd.read_csv(csv_path)
        data = df.iloc[:, 1:].values.astype(np.float32)

        n = len(data)
        train_end = int(n * 0.7)
        val_end = int(n * 0.85)

        mean = data[:train_end].mean(axis=0, keepdims=True)
        std = data[:train_end].std(axis=0, keepdims=True) + 1e-6
        data = (data - mean) / std

        if split == "train":
            self.data = data[:train_end]
        elif split == "val":
            self.data = data[train_end:val_end]
        else:
            self.data = data[val_end:]

        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + self.seq_len : idx + self.seq_len + self.pred_len]
        return torch.tensor(x), torch.tensor(y)


def train_and_evaluate(use_kernel: bool, seq_len: int = 1024, pred_len: int = 96, epochs: int = 3):
    torch.manual_seed(42)
    train_ds = ETTDataset("data/ETTh1.csv", seq_len=seq_len, pred_len=pred_len, split="train")
    test_ds = ETTDataset("data/ETTh1.csv", seq_len=seq_len, pred_len=pred_len, split="test")

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model = TimeSeriesCrossForecaster(num_features=7, pred_len=pred_len, d_model=64, n_heads=4, use_kernel=use_kernel)
    # Added weight_decay=1e-2 to prevent overfitting
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    criterion = nn.MSELoss()

    name = "Hybrid SCAN+Kernel" if use_kernel else "Softmax Baseline"
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"[{name}] Epoch {epoch}/{epochs} | Train MSE: {total_loss / len(train_loader):.4f}")

    train_time = time.perf_counter() - start_time

    model.eval()
    test_mse, test_mae, batches = 0.0, 0.0, 0
    with torch.no_grad():
        for x, y in test_loader:
            pred = model(x)
            test_mse += criterion(pred, y).item()
            test_mae += torch.abs(pred - y).mean().item()
            batches += 1

    print(f"--> [{name}] Test MSE: {test_mse / batches:.4f} | Test MAE: {test_mae / batches:.4f} | Time: {train_time:.1f}s")

    # Inspect learned per-head Interrupt Gate weights (alpha)
    if use_kernel and hasattr(model.cross_attn, "gate_logits"):
        alphas = torch.sigmoid(model.cross_attn.gate_logits).detach().squeeze().tolist()
        print(f"    Learned Head Interrupt Gates (Local vs Global blend): {[round(a, 3) for a in alphas]}\n")
    else:
        print()


if __name__ == "__main__":
    print("Training Softmax Baseline vs. Hybrid SCAN + Global Kernel on ETTh1...\n")
    train_and_evaluate(use_kernel=False, seq_len=1024, pred_len=96, epochs=3)
    train_and_evaluate(use_kernel=True, seq_len=1024, pred_len=96, epochs=3)
