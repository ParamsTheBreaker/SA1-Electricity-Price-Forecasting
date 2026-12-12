import numpy as np
import torch
import torch.nn as nn

from .deep_base import DeepPointModel


def _odd_at_most(n, cap):
    k = min(int(n), int(cap))
    if k % 2 == 0:
        k -= 1
    return max(3, k)


class _MovingAvg(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        pad = (self.kernel_size - 1) // 2
        front = x[:, 0:1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, pad, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)


class _SeriesDecomp(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = _MovingAvg(kernel_size)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        return x - moving_mean, moving_mean


class DLinearNet(nn.Module):
    """DLinear with trend/seasonal decomposition and channel-wise linear maps.

    The upstream implementation returns (seasonal + trend)[:, 0, :], i.e. only the
    price channel, which leaves every covariate channel with a zero gradient. Here
    the channel dimension is aggregated with a learnable weight vector

        out = sum_c w_c * (seasonal + trend)[:, c, :]

    initialized to [1, 0, ..., 0] so the model starts equivalent to the original
    one-channel behaviour and can learn to use covariates during training.
    """

    def __init__(self, seq_len, pred_len, in_ch, individual=True, kernel_size=25):
        super().__init__()
        self.individual = individual
        self.in_ch = in_ch
        self.seq_len = seq_len
        self.pred_len = pred_len
        # The trend needs a kernel shorter than the window, otherwise it is constant.
        self.kernel_size = _odd_at_most(kernel_size, seq_len // 2 + 1)
        self.decomp = _SeriesDecomp(self.kernel_size)

        n_groups = in_ch if individual else 1
        self.w_seasonal = nn.Parameter(torch.full((n_groups, pred_len, seq_len), 1.0 / seq_len))
        self.w_trend = nn.Parameter(torch.full((n_groups, pred_len, seq_len), 1.0 / seq_len))
        self.b_seasonal = nn.Parameter(torch.zeros(n_groups, pred_len))
        self.b_trend = nn.Parameter(torch.zeros(n_groups, pred_len))

        self.channel_mix = nn.Parameter(torch.zeros(in_ch))
        with torch.no_grad():
            self.channel_mix[0] = 1.0

    @staticmethod
    def _channel_linear(x, w, b):
        if w.shape[0] == 1 and x.shape[1] != 1:
            w = w.expand(x.shape[1], -1, -1)
            b = b.expand(x.shape[1], -1)
        return torch.einsum("bcl,cpl->bcp", x, w) + b.unsqueeze(0)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        seasonal, trend = self.decomp(x)
        seasonal = seasonal.permute(0, 2, 1)
        trend = trend.permute(0, 2, 1)
        s_out = self._channel_linear(seasonal, self.w_seasonal, self.b_seasonal)
        t_out = self._channel_linear(trend, self.w_trend, self.b_trend)
        return torch.einsum("bcp,c->bp", s_out + t_out, self.channel_mix)


class DLinear(DeepPointModel):
    name = "dlinear"

    def __init__(self, in_ch=8, individual=True, kernel_size=25, **kwargs):
        super().__init__(**kwargs)
        self.net = DLinearNet(self.seq_len, self.pred_len, in_ch,
                              individual=individual, kernel_size=kernel_size).to(self.device)

    def channel_usage(self, names=None, top=5):
        w = self.net.channel_mix.detach().cpu().numpy()
        idx = np.argsort(-np.abs(w))
        out = []
        for i in idx[:top]:
            label = names[i - 1] if (names is not None and i > 0) else ("price" if i == 0 else f"ch{i}")
            out.append((label, float(w[i])))
        return out
