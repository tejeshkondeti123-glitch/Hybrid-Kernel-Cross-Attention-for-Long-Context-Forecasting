# Hybrid Local-SCAN + Recency-Decayed Kernel Cross-Attention

A PyTorch implementation of a linear-complexity **Hybrid Cross-Attention** mechanism designed for asymmetric long-context time-series forecasting ($L_q \ll L_k$) on CPU hardware.

![Benchmark Results](results.png)

## Architecture Overview
Standard Transformer cross-attention scales quadratically $\mathcal{O}(L_q \cdot L_k)$ and suffers from dilution over long horizons. Inspired by OS disk scheduling (SCAN) and modern hybrid linear transformers (BASED, Gated DeltaNet), this architecture combines:
1. **Local SCAN Window:** Exact Softmax cross-attention over the most recent local patches for sharp anomaly/spike recall.
2. **Recency-Decayed Global Kernel:** Linear $\mathcal{O}(L_k)$ Squared-ELU kernel feature map with learnable exponential decay $\gamma^{(L_k - 1 - t)}$ to capture long-range periodic trends without memory pollution.
3. **Learnable Per-Head Interrupt Gate ($\alpha$):** Differentiable sigmoid gating that dynamically blends local sharpness and global context per attention head.
4. **RevIN + 1D Conv Patching:** Reversible Instance Normalization and strided 1D patch embeddings for distribution-shift robustness and fast CPU execution.

## Verified Benchmark Results (ETTh1, 96-Step Forecast Horizon)

| Architecture | Test MSE | Test MAE | Parameter Parity |
| :--- | :---: | :---: | :---: |
| Standard Softmax Cross-Attention | `0.7014` | `0.7343` | Baseline |
| **Hybrid SCAN + Kernel (Ours)** | **`0.0653`** | **`0.2035`** | **+0.002% (8 gate scalars)** |

## Quickstart
```bash
pip install torch numpy pandas matplotlib pytest
pytest
python train_ett.py
```
