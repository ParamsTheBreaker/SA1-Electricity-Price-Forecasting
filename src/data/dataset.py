import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import Dataset

# Above this size the windows are sliced on the fly instead of materialized.
DEFAULT_MEM_CAP_MB = 512.0


class PriceWindowDataset(Dataset):
    """Sliding-window dataset for a price series with optional covariates.

    Channel 0 is the price scaled by center/scale; the remaining channels are the
    covariates. Targets are the next pred_len steps and, with residual=True, are
    expressed relative to the last price inside the window.
    """

    def __init__(self, series, input_len=24, pred_len=1, stride=1,
                 center=None, scale=None, exog=None, residual=False,
                 materialize=None, mem_cap_mb=DEFAULT_MEM_CAP_MB):
        self.series = np.asarray(series, dtype=np.float32)
        self.exog = None if exog is None else np.asarray(exog, dtype=np.float64)
        if self.exog is not None:
            if len(self.exog) != len(self.series):
                raise ValueError(
                    f"exog length {len(self.exog)} does not match series length {len(self.series)}")
            if self.exog.ndim != 2:
                raise ValueError(f"exog must be 2-D [T, k], got shape {self.exog.shape}")
            if not np.isfinite(self.exog).all():
                raise ValueError("exog contains NaN/inf; forward fill and clip it before use")
            self.exog = self.exog.astype(np.float32)

        self.input_len = int(input_len)
        self.pred_len = int(pred_len)
        self.stride = max(1, int(stride))
        self.center = center
        self.scale = scale
        self.residual = residual
        self.n_ch = 1 + (0 if self.exog is None else self.exog.shape[1])

        n_win = len(self.series) - self.input_len - self.pred_len + 1
        self.indices = np.arange(0, max(0, n_win), self.stride, dtype=np.int64)

        est_mb = self.indices.size * (self.input_len * self.n_ch + self.pred_len) * 4 / 1024 ** 2
        self.est_mb = float(est_mb)
        self.materialized = (est_mb <= mem_cap_mb) if materialize is None else bool(materialize)
        self._X = None
        self._Y = None
        if self.materialized:
            self._build()

    def _build(self):
        idx = self.indices
        L, P = self.input_len, self.pred_len
        s = self.series
        X = np.empty((idx.size, L, self.n_ch), dtype=np.float32)

        win = sliding_window_view(s, L)[idx]
        if self.center is not None:
            X[:, :, 0] = (win - self.center) / self.scale
        else:
            X[:, :, 0] = win
        if self.exog is not None:
            we = sliding_window_view(self.exog, L, axis=0)[idx]
            X[:, :, 1:] = we.transpose(0, 2, 1)

        last = s[idx + L - 1]
        tgt = sliding_window_view(s, P)[idx + L]
        if self.center is not None:
            if self.residual:
                Y = (tgt - last[:, None]) / self.scale
            else:
                Y = (tgt - self.center) / self.scale
        else:
            Y = np.array(tgt, dtype=np.float32)

        self._X = np.ascontiguousarray(X)
        self._Y = np.ascontiguousarray(Y, dtype=np.float32)

    def __len__(self):
        return int(self.indices.size)

    def __getitem__(self, i):
        if self.materialized:
            return torch.from_numpy(self._X[i]), torch.from_numpy(self._Y[i])

        s0 = int(self.indices[i])
        L = self.input_len
        x = self.series[s0: s0 + L]
        y = self.series[s0 + L: s0 + L + self.pred_len]
        if self.center is not None:
            if self.residual:
                y = y - self.series[s0 + L - 1]
            x = (x - self.center) / self.scale
            y = y / self.scale if self.residual else (y - self.center) / self.scale
        if self.exog is not None:
            x = np.concatenate([x[:, None], self.exog[s0: s0 + L]], axis=1)
        return torch.tensor(x), torch.tensor(y)
