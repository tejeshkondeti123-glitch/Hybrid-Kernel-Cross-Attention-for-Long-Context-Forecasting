import sys
import os
import math
import time
import torch
import torch.nn as nn

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.attention import StandardCrossAttention, KernelCrossAttention


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 65536):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TimeSeriesCrossForecaster(nn.Module):
    """
    CATS / PatchTST-inspired Cross-Attention Forecaster with RevIN + 1D Conv Patching.
    """

    def __init__(
        self,
        num_features: int,
        pred_len: int,
        d_model: int = 64,
        n_heads: int = 4,
        patch_size: int = 8,
        use_kernel: bool = True,
    ):
        super().__init__()
        self.patch_size = patch_size
        # 1D Conv groups `patch_size` hourly points into 1 semantic patch token (8x faster on CPU!)
        self.patch_embed = nn.Conv1d(
            in_channels=num_features,
            out_channels=d_model,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        self.future_queries = nn.Parameter(torch.randn(1, pred_len, d_model) * 0.02)

        self.cross_attn = (
            KernelCrossAttention(d_model, n_heads, window_size=32)
            if use_kernel
            else StandardCrossAttention(d_model, n_heads)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_features)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        # 1. RevIN: Normalize each window by its own mean & std (fixes distribution shift!)
        mean = history.mean(dim=1, keepdim=True)
        std = history.std(dim=1, keepdim=True) + 1e-5
        x_norm = (history - mean) / std

        # 2. Patchify: (B, L_k, C) -> (B, C, L_k) -> (B, d_model, L_patches) -> (B, L_patches, d_model)
        B = history.shape[0]
        kv = self.patch_embed(x_norm.transpose(1, 2)).transpose(1, 2)
        kv = self.pos_enc(kv)

        # 3. Cross-Attention + Residual FFN Decoder Block
        q = self.future_queries.expand(B, -1, -1)
        q = self.norm1(q + self.cross_attn(q, kv, kv))
        q = self.norm2(q + self.ffn(q))

        # 4. Project to future horizon & de-normalize (RevIN inverse)
        out = self.head(q)
        return out * std + mean


def run_benchmark():
    torch.manual_seed(42)
    batch_size = 8
    num_features = 7
    pred_len = 96
    lookback_lengths = [512, 2048, 8192, 16384]

    print(f"{'Lookback (L_k)':<15} | {'Model':<10} | {'Latency (ms)':<14}")
    print("-" * 45)

    for L_k in lookback_lengths:
        x = torch.randn(batch_size, L_k, num_features)
        for name, use_kernel in [("Softmax", False), ("Hybrid", True)]:
            model = TimeSeriesCrossForecaster(num_features, pred_len, use_kernel=use_kernel)
            model.eval()

            with torch.no_grad():
                _ = model(x)

            start = time.perf_counter()
            with torch.no_grad():
                for _ in range(10):
                    _ = model(x)
            elapsed_ms = ((time.perf_counter() - start) / 10.0) * 1000
            print(f"{L_k:<15} | {name:<10} | {elapsed_ms:<14.2f}")


if __name__ == "__main__":
    run_benchmark()
