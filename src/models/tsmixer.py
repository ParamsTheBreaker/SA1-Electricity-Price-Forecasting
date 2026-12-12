import torch
import torch.nn as nn

from .deep_base import DeepPointModel


class _MixerBlock(nn.Module):

    def __init__(self, seq_len, in_ch, d_model, dropout):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Linear(seq_len, d_model), nn.ReLU(),
            nn.Linear(d_model, seq_len), nn.Dropout(dropout))
        self.channel = nn.Sequential(
            nn.Linear(in_ch, d_model), nn.ReLU(),
            nn.Linear(d_model, in_ch), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.temporal(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.channel(x)
        return x


class TSMixerNet(nn.Module):

    def __init__(self, seq_len, pred_len, in_ch, d_model=32, e_layers=2, dropout=0.1,
                 quantiles=None):
        super().__init__()
        self.pred_len = pred_len
        self.n_q = len(quantiles) if quantiles else 1
        self.blocks = nn.ModuleList(
            [_MixerBlock(seq_len, in_ch, d_model, dropout) for _ in range(e_layers)])
        self.projection = nn.Linear(seq_len, pred_len * self.n_q)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        for blk in self.blocks:
            x = blk(x)
        out = self.projection(x.transpose(1, 2))
        b, c, _ = out.shape
        out = out.reshape(b, c, self.pred_len, self.n_q)[:, 0]
        return out.squeeze(-1) if self.n_q == 1 else out


class TSMixer(DeepPointModel):
    name = "tsmixer"

    def __init__(self, in_ch=8, d_model=32, e_layers=2, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.net = TSMixerNet(self.seq_len, self.pred_len, in_ch,
                              d_model=d_model, e_layers=e_layers,
                              dropout=dropout, quantiles=self.quantiles).to(self.device)
