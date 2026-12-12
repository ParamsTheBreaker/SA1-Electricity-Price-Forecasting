import torch
import torch.nn as nn
import torch.nn.functional as F

from .deep_base import DeepPointModel


class _BiasLayerNorm(nn.Module):

    def __init__(self, ndim, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class _ResBlock(nn.Module):

    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1, bias=True):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=bias)
        self.fc2 = nn.Linear(hidden_dim, output_dim, bias=bias)
        self.fc3 = nn.Linear(input_dim, output_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.ln = _BiasLayerNorm(output_dim, bias=bias)

    def forward(self, x):
        out = self.relu(self.fc1(x))
        out = self.dropout(self.fc2(out))
        out = out + self.fc3(x)
        return self.ln(out)


class TiDENet(nn.Module):

    def __init__(self, seq_len, pred_len, n_mark, d_model=32, d_ff=64,
                 e_layers=1, d_layers=1, feature_encode_dim=2, dropout=0.1, bias=True,
                 internal_norm=False, center_out=True, quantiles=None):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_mark = max(1, n_mark)
        self.feature_encode_dim = feature_encode_dim
        self.internal_norm = internal_norm
        self.n_q = len(quantiles) if quantiles else 1
        # Only one of the two may add the level back: the outer residual
        # connection in DeepPointModel, or the internal de-normalization.
        self.center_out = center_out
        flatten_dim = seq_len + (seq_len + pred_len) * feature_encode_dim
        self.feature_encoder = _ResBlock(self.n_mark, d_model, feature_encode_dim, dropout, bias)
        self.encoders = nn.Sequential(
            _ResBlock(flatten_dim, d_model, d_model, dropout, bias),
            *[_ResBlock(d_model, d_model, d_model, dropout, bias) for _ in range(e_layers - 1)])
        self.decoders = nn.Sequential(
            *[_ResBlock(d_model, d_model, d_model, dropout, bias) for _ in range(d_layers - 1)],
            nn.Linear(d_model, pred_len * self.n_q, bias=bias))
        self.temporal_decoder = _ResBlock(self.n_q + feature_encode_dim, d_ff, self.n_q,
                                          dropout, bias)
        self.residual_proj = nn.Linear(seq_len, pred_len * self.n_q, bias=bias)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        B = x.size(0)
        price = x[:, :, :1]
        if x.size(-1) > 1:
            marks = x[:, :, 1:]
        else:
            marks = torch.zeros(B, self.seq_len, 1, device=x.device, dtype=x.dtype)

        if self.internal_norm:
            means = price.mean(1, keepdim=True).detach()
            centered = price - means
            stdev = torch.sqrt(centered.var(1, keepdim=True, unbiased=False) + 1e-5)
            x_norm = centered / stdev
        else:
            means = stdev = None
            x_norm = price

        feat = self.feature_encoder(marks)
        fut = marks[:, -1:, :].expand(B, self.pred_len, marks.size(-1))
        feat_all = torch.cat([feat, self.feature_encoder(fut)], dim=1)

        hidden = self.encoders(torch.cat([x_norm.squeeze(-1), feat_all.reshape(B, -1)], dim=-1))
        decoded = self.decoders(hidden).reshape(B, self.pred_len, self.n_q)
        out = self.temporal_decoder(
            torch.cat([feat_all[:, -self.pred_len:, :], decoded], dim=-1))
        out = out + self.residual_proj(x_norm.squeeze(-1)).reshape(B, self.pred_len, self.n_q)
        if self.internal_norm:
            out = out * stdev.squeeze(-1).unsqueeze(-1)
            if self.center_out:
                out = out + means.squeeze(-1).unsqueeze(-1)
        return out.squeeze(-1) if self.n_q == 1 else out


class TiDE(DeepPointModel):
    name = "tide"

    def __init__(self, n_mark=7, d_model=32, d_ff=64, e_layers=1, d_layers=1,
                 feature_encode_dim=2, dropout=0.1, internal_norm=None, **kwargs):
        super().__init__(**kwargs)
        # The outer residual (+last) and the internal instance normalization both
        # restore the level; center_out=False keeps it single when internal_norm is
        # forced on while residual is still active.
        if internal_norm is None:
            internal_norm = not self.residual
        center_out = not self.residual
        self.net = TiDENet(self.seq_len, self.pred_len, n_mark=n_mark,
                           d_model=d_model, d_ff=d_ff, e_layers=e_layers,
                           d_layers=d_layers, feature_encode_dim=feature_encode_dim,
                           dropout=dropout, internal_norm=internal_norm,
                           center_out=center_out, quantiles=self.quantiles).to(self.device)
