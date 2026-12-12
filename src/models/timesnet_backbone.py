import torch
import torch.nn as nn
import torch.nn.functional as F

# Inception Convolution
class InceptionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_kernels=6):
        super().__init__()
        self.kernels = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=2 * i + 1, padding=i)
            for i in range(num_kernels)
        ])
        self.proj = nn.Conv2d(out_channels * num_kernels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.proj(torch.cat([k(x) for k in self.kernels], dim=1))

# Fast Fourier Transform to explore period of data
def FFT_for_Period(x, k=2):
    xf = torch.fft.rfft(x, dim=1)
    frequency_list = abs(xf).mean(0).mean(-1)
    frequency_list[0] = 0
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()
    period = x.shape[1] // top_list
    period_weight = abs(xf).mean(-1)[:, top_list]
    return period, period_weight


class TimesBlock(nn.Module):
    def __init__(self, seq_len, pred_len, top_k, d_model, d_ff, num_kernels=6, fixed_period=None):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.fixed_period = tuple(fixed_period) if fixed_period else None
        self.top_k = len(self.fixed_period) if self.fixed_period else top_k
        self.conv = nn.Sequential(
            InceptionBlock(d_model, d_ff, num_kernels),
            nn.GELU(),
            InceptionBlock(d_ff, d_model, num_kernels),
        )

    def forward(self, x):
        B, T, N = x.size()
        if self.fixed_period is None:
            period_list, period_weight = FFT_for_Period(x, self.top_k)
        else:
            period_list = list(self.fixed_period)
            period_weight = torch.ones(B, self.top_k, device=x.device, dtype=x.dtype)
        res = []
        for i in range(self.top_k):
            period = period_list[i]
            if T % period != 0:
                length = ((T // period) + 1) * period
                padding = torch.zeros([B, length - T, N], device=x.device, dtype=x.dtype)
                out = torch.cat([x, padding], dim=1)
            else:
                length = T
                out = x
            out = out.reshape(B, length // period, period, N).permute(0, 3, 1, 2).contiguous()
            out = self.conv(out)
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N)
            res.append(out[:, :T, :])

        res = torch.stack(res, dim=-1)
        period_weight = F.softmax(period_weight, dim=1)
        period_weight = period_weight.unsqueeze(1).unsqueeze(1).repeat(1, T, N, 1)
        res = torch.sum(res * period_weight, dim=-1)
        return res + x


class TimesNetBackbone(nn.Module):
    def __init__(self, seq_len, pred_len, top_k=2, d_model=32, d_ff=64,
                 e_layers=1, num_kernels=6, dropout=0.1, in_ch=1, fixed_period=None):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.embedding = nn.Linear(in_ch, d_model)
        self.blocks = nn.ModuleList([
            TimesBlock(seq_len, pred_len, top_k, d_model, d_ff, num_kernels, fixed_period)
            for _ in range(e_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1)  # [B, T, 1]
        x = self.embedding(x)  # [B, T, d_model]
        for block in self.blocks:
            x = block(x)
        return self.norm(self.dropout(x))     # [B, T, d_model]