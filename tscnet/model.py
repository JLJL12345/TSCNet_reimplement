"""Temporal Slice Consistency Network (Sec. 2.2 of the paper)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def sinusoidal(n: int, dim: int) -> torch.Tensor:
    """Fixed sinusoidal table for positions 0..n-1 -> (n, dim)."""
    pos = torch.arange(n).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(n, dim)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: dim // 2])
    return pe


class TSCNet(nn.Module):
    """Input: R, C of shape (B, 3, n_pick, T_max, L_f) and freq labels (B, n_pick).

    Tokens: every slice is split along space into N_p = L_f / w_p patches of
    shape (3, T_max, w_p); order is [R slices ..., C slices ...], each slice
    contributing its N_p patches in spatial order. N = 2 * n_pick * N_p.
    """

    def __init__(
        self,
        n_pick: int = 8,
        t_max: int = 8,
        fixed_len: int = 64,
        patch_w: int = 8,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 3,
        mlp_ratio: float = 2.0,
        head_hidden: int = 128,
        dropout: float = 0.1,
        head_dropout: float = 0.3,
        pe_dims=(85, 85, 86),
    ):
        super().__init__()
        assert fixed_len % patch_w == 0
        assert sum(pe_dims) == d_model
        self.n_pick, self.t_max, self.fixed_len, self.patch_w = n_pick, t_max, fixed_len, patch_w
        self.n_p = fixed_len // patch_w
        self.n_tokens = 2 * n_pick * self.n_p

        # Slice tokenization: x_i = W_e vec(P_i)
        self.embed = nn.Linear(3 * t_max * patch_w, d_model)

        # Frozen structural encoding [e_dir ; e_slice ; e_patch]
        d_dir, d_slice, d_patch = pe_dims
        direction = torch.arange(2).repeat_interleave(n_pick * self.n_p)
        slice_idx = torch.arange(n_pick).repeat_interleave(self.n_p).repeat(2)
        patch_idx = torch.arange(self.n_p).repeat(2 * n_pick)
        content = torch.cat(
            [sinusoidal(2, d_dir)[direction], sinusoidal(n_pick, d_slice)[slice_idx],
             sinusoidal(self.n_p, d_patch)[patch_idx]],
            dim=1,
        )
        self.register_buffer("pos_content", content.unsqueeze(0), persistent=False)  # (1, N, d)

        # Learnable frequency embedding (0 = high, 1 = low)
        self.freq_embed = nn.Embedding(2, d_model)

        # Classification token and its learnable positional embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.cls_pos = nn.Parameter(torch.zeros(1, 1, d_model))

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=int(d_model * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)

        # y = sigma(MLP(Proj(LN(z_cls))))
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.head = nn.Sequential(nn.Linear(d_model, head_hidden), nn.ReLU(inplace=True), nn.Dropout(head_dropout),
                                  nn.Linear(head_hidden, 1))

        # linear layers keep the PyTorch default initialization
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.cls_pos, std=0.02)
        nn.init.trunc_normal_(self.freq_embed.weight, std=0.02)

    def tokenize(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3, n, T, L_f) -> (B, n * N_p, 3 * T * w_p)."""
        b, c, n, t, l = x.shape
        x = x.reshape(b, c, n, t, self.n_p, self.patch_w)
        x = x.permute(0, 2, 4, 1, 3, 5)  # (B, n, N_p, 3, T, w_p)
        return x.reshape(b, n * self.n_p, c * t * self.patch_w)

    def forward(self, R: torch.Tensor, C: torch.Tensor, freq: torch.Tensor) -> torch.Tensor:
        """freq: (B, n_pick) frequency label per slice; the slice builder always gives
        [0] * (n_pick / 2) + [1] * (n_pick / 2) (high-frequency slices first)."""
        """Returns logits (B,). Apply sigmoid for the fake probability."""
        b = R.shape[0]
        tokens = torch.cat([self.tokenize(R), self.tokenize(C)], dim=1)  # (B, N, 3*T*w_p)
        x = self.embed(tokens)

        # each token inherits the frequency label of its source slice (same layout in R and C)
        tok_freq = freq.repeat_interleave(self.n_p, dim=1).repeat(1, 2)  # (B, N)
        pos = self.pos_content + self.freq_embed(tok_freq)

        x = x + pos
        cls = (self.cls_token + self.cls_pos).expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.encoder(x)
        z = self.proj(self.norm(x[:, 0]))
        return self.head(z).squeeze(-1)


def build_model(**kw) -> TSCNet:
    return TSCNet(**kw)
