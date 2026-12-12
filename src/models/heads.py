import torch
import torch.nn as nn


class LinearHead(nn.Module):
    """Single-step point prediction head."""
    def __init__(self, d_model, pred_len=1):
        super().__init__()
        self.proj = nn.Linear(d_model, pred_len)

    def forward(self, feat):
        # feat: [B, T, d_model] -> use last pred_len steps
        return self.proj(feat[:, -1:, :]).squeeze(1)  # [B, pred_len]


class QuantileHead(nn.Module):
    """Multi-quantile prediction head."""
    def __init__(self, d_model, pred_len=1, quantiles=(0.1, 0.5, 0.9)):
        super().__init__()
        self.quantiles = tuple(quantiles)
        self.pred_len = pred_len
        self.proj = nn.Linear(d_model, pred_len * len(self.quantiles))

    def forward(self, feat):
        out = self.proj(feat[:, -1:, :]).squeeze(1)  # [B, pred_len * Q]
        return out.view(-1, self.pred_len, len(self.quantiles))  # [B, pred_len, Q]