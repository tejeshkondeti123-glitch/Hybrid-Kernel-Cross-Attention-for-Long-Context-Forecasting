import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class StandardCrossAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        out, _ = self.attn(q, k, v, need_weights=False)
        return out


class KernelCrossAttention(nn.Module):
    """
    Hybrid Local-SCAN + Recency-Decayed Global Kernel Cross-Attention.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: int = 32,
        dropout: float = 0.1,
        eps: float = 1e-6,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window_size = window_size
        self.eps = eps

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # Learnable per-head Interrupt Gate & Recency Decay rate (Gated DeltaNet inspired)
        self.gate_logits = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.decay_logits = nn.Parameter(torch.ones(1, n_heads, 1, 1) * 2.0)

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        x_scaled = x / math.sqrt(self.d_head)
        return (F.elu(x_scaled) + 1.0) ** 2

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, L_q, _ = q.shape
        _, L_k, _ = k.shape

        Q = self.q_proj(q).view(B, L_q, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(k).view(B, L_k, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(v).view(B, L_k, self.n_heads, self.d_head).transpose(1, 2)

        if L_k <= self.window_size:
            out = F.scaled_dot_product_attention(Q, K, V, dropout_p=self.dropout.p if self.training else 0.0)
        else:
            # 1. LOCAL SCAN PATH: Exact Softmax on most recent `window_size` tokens
            K_local = K[:, :, -self.window_size :, :]
            V_local = V[:, :, -self.window_size :, :]
            local_out = F.scaled_dot_product_attention(
                Q, K_local, V_local, dropout_p=self.dropout.p if self.training else 0.0
            )

            # 2. GLOBAL KERNEL PATH with Learnable Recency Decay
            Q_phi = self.feature_map(Q)
            K_phi = self.feature_map(K)

            # Apply exponential recency decay: gamma^(L_k - 1 - t)
            gamma = torch.sigmoid(self.decay_logits)  # (1, H, 1, 1) in (0, 1)
            distances = torch.arange(L_k - 1, -1, -1, device=k.device, dtype=k.dtype).view(1, 1, L_k, 1)
            decay_weights = torch.pow(gamma, distances)
            K_phi_decayed = K_phi * decay_weights

            KV = torch.einsum("bhld,bhlm->bhdm", K_phi_decayed, V)
            K_sum = K_phi_decayed.sum(dim=2)
            Z = 1.0 / (torch.einsum("bhld,bhd->bhl", Q_phi, K_sum) + self.eps)

            global_out = torch.einsum("bhld,bhdm->bhlm", Q_phi, KV) * Z.unsqueeze(-1)
            global_out = self.dropout(global_out)

            # 3. INTERRUPT GATE: Blend local spikes + recency-weighted global trends
            alpha = torch.sigmoid(self.gate_logits)
            out = alpha * local_out + (1.0 - alpha) * global_out

        out = out.transpose(1, 2).contiguous().view(B, L_q, self.d_model)
        return self.out_proj(out)
