import sys
import os
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.attention import KernelCrossAttention


def test_shapes_and_gradients():
    model = KernelCrossAttention(d_model=64, n_heads=4)
    q = torch.randn(2, 96, 64, requires_grad=True)
    k = torch.randn(2, 2048, 64, requires_grad=True)
    v = torch.randn(2, 2048, 64, requires_grad=True)

    out = model(q, k, v)
    assert out.shape == (2, 96, 64), f"Expected (2, 96, 64), got {out.shape}"

    loss = out.sum()
    loss.backward()
    assert not torch.isnan(q.grad).any(), "NaN gradients detected in Q"
    assert not torch.isnan(k.grad).any(), "NaN gradients detected in K"
