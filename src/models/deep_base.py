import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .base import BasePointModel
from ..data.dataset import PriceWindowDataset
from ..trainer.seq_trainer import fit_with_early_stopping
from ..losses import mse_loss, mae_loss, huber_loss, pinball_loss
from functools import partial


class DeepPointModel(BasePointModel):

    def __init__(self, seq_len=24, pred_len=1, lr=1e-3, batch_size=64,
                 epochs=50, patience=15, train_stride=1, val_stride=4,
                 weight_decay=1e-4, loss="mae", quantiles=None,
                 huber_delta=1.0, residual=True, device=None):
        # stride=1: adjacent windows overlap heavily, so subsampling drops samples
        # and locks the sampling phase.
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.train_stride = train_stride
        # val_stride only affects early-stopping cost, not comparability.
        self.val_stride = val_stride
        self.weight_decay = weight_decay
        self.residual = residual
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.quantiles = tuple(float(q) for q in quantiles) if quantiles else None
        self.n_q = len(self.quantiles) if self.quantiles else 1
        if self.quantiles:
            self.loss_fn = partial(pinball_loss, quantiles=self.quantiles)
        elif loss == "mae":
            self.loss_fn = mae_loss
        elif loss == "huber":
            self.loss_fn = partial(huber_loss, delta=huber_delta)
        elif loss == "mse":
            self.loss_fn = mse_loss
        else:
            raise ValueError(f"unknown loss: {loss}")
        self.net = None
        self.head = nn.Identity().to(self.device)
        self.center = None
        self.scale = None
        self.train_windows = 0
        self.train_windows_mb = 0.0

    def _loader(self, series, stride, shuffle, exog=None, residual=None):
        res = self.residual if residual is None else residual
        ds = PriceWindowDataset(
            series, input_len=self.seq_len, pred_len=self.pred_len,
            stride=stride, center=self.center, scale=self.scale, exog=exog,
            residual=res,
        )
        # Materialized windows are shared read-only views, so keep a single worker.
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=0, pin_memory=(self.device == "cuda")), ds

    def _fit_scale(self, series):
        series = np.asarray(series, dtype=np.float64)
        self.center = float(np.median(series))
        q75, q25 = np.percentile(series, [75, 25])
        spread = float(q75 - q25)
        self.scale = spread if np.isfinite(spread) and spread > 0 else 1.0

    def fit(self, train_series, val_series=None, train_exog=None, val_exog=None):
        self._fit_scale(train_series)
        train_loader, train_ds = self._loader(
            train_series, self.train_stride, True, train_exog)
        self.train_windows = len(train_ds)
        self.train_windows_mb = train_ds.est_mb if train_ds.materialized else 0.0
        del train_ds
        val_loader = None
        if val_series is not None:
            val_loader, _ = self._loader(val_series, self.val_stride, False, val_exog)
        optimizer = torch.optim.Adam(
            list(self.net.parameters()) + list(self.head.parameters()),
            lr=self.lr, weight_decay=self.weight_decay)
        fit_with_early_stopping(
            self.net, self.head, train_loader, val_loader,
            optimizer, self.loss_fn, self.device,
            epochs=self.epochs, patience=self.patience,
        )
        return self

    def predict(self, series, stride=1, exog=None):
        loader, _ = self._loader(series, stride, False, exog)
        self.net.eval()
        outs = []
        with torch.no_grad():
            for xb, _ in loader:
                outs.append(self.net(xb.to(self.device)).cpu().numpy())
        preds = np.concatenate(outs, axis=0)
        if self.residual:
            last = np.asarray(series, dtype=np.float64)[
                self.seq_len - 1: self.seq_len - 1 + len(preds)]
            add = last[:, None] if preds.ndim == 2 else last[:, None, None]
            return preds * self.scale + add
        return preds * self.scale + self.center

    def predict_targets(self, series, stride=1):
        """Return the ground-truth target aligned with predict()."""
        loader, _ = self._loader(series, stride, False, residual=False)
        ys = []
        with torch.no_grad():
            for _, yb in loader:
                ys.append(yb.numpy())
        return np.concatenate(ys, axis=0) * self.scale + self.center
