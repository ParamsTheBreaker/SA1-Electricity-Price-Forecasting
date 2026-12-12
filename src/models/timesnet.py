import numpy as np
import torch
from functools import partial
from torch.utils.data import DataLoader

from .base import BasePointModel
from .timesnet_backbone import TimesNetBackbone
from .heads import LinearHead, QuantileHead
from ..data.dataset import PriceWindowDataset
from ..trainer.seq_trainer import fit_with_early_stopping
from ..losses import mse_loss, mae_loss, huber_loss, pinball_loss


class TimesNetModel(BasePointModel):
    name = "timesnet"

    def __init__(self, seq_len=288, pred_len=1, top_k=2, d_model=32, d_ff=64,
                 e_layers=1, num_kernels=6, dropout=0.1,
                 head="linear", quantiles=(0.1, 0.5, 0.9),
                 loss="mae", huber_delta=1.0, in_ch=1, fixed_period=None,
                 lr=1e-3, batch_size=64, epochs=50, patience=5,
                 train_stride=1, val_stride=4, weight_decay=1e-4, device=None):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.head_type = head
        self.quantiles = quantiles
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.train_stride = train_stride
        self.val_stride = val_stride
        self.weight_decay = weight_decay
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.net = TimesNetBackbone(
            seq_len=seq_len, pred_len=pred_len, top_k=top_k,
            d_model=d_model, d_ff=d_ff, e_layers=e_layers,
            num_kernels=num_kernels, dropout=dropout, in_ch=in_ch,
            fixed_period=fixed_period,
        ).to(self.device)

        if head == "linear":
            self.head = LinearHead(d_model, pred_len=pred_len).to(self.device)
            if loss == "mse":
                self.loss_fn = mse_loss
            elif loss == "mae":
                self.loss_fn = mae_loss
            elif loss == "huber":
                self.loss_fn = partial(huber_loss, delta=huber_delta)
            else:
                raise ValueError(f"unknown loss: {loss}")
        elif head == "quantile":
            self.head = QuantileHead(d_model, pred_len=pred_len, quantiles=quantiles).to(self.device)
            self.loss_fn = lambda p, t: pinball_loss(p, t, quantiles)
        else:
            raise ValueError(f"unknown head: {head}")

        self.center = None
        self.scale = None

    def _loader(self, series, stride, shuffle, exog=None):
        ds = PriceWindowDataset(
            series, input_len=self.seq_len, pred_len=self.pred_len,
            stride=stride, center=self.center, scale=self.scale, exog=exog,
        )
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=0, pin_memory=(self.device == "cuda")), ds

    def fit(self, train_series, val_series=None, train_exog=None, val_exog=None):
        train_series = np.asarray(train_series, dtype=np.float64)
        self.center = float(np.median(train_series))
        q75, q25 = np.percentile(train_series, [75, 25])
        scale = float(q75 - q25)
        self.scale = scale if np.isfinite(scale) and scale > 0 else 1.0

        train_loader, _ = self._loader(train_series, self.train_stride, shuffle=True, exog=train_exog)
        val_loader = None
        if val_series is not None:
            val_loader, _ = self._loader(val_series, self.val_stride, shuffle=False, exog=val_exog)

        optimizer = torch.optim.Adam(
            list(self.net.parameters()) + list(self.head.parameters()),
            lr=self.lr, weight_decay=self.weight_decay
        )
        fit_with_early_stopping(
            self.net, self.head, train_loader, val_loader,
            optimizer, self.loss_fn, self.device,
            epochs=self.epochs, patience=self.patience,
        )
        return self

    def predict(self, series, stride=1, exog=None):
        loader, ds = self._loader(series, stride, shuffle=False, exog=exog)
        self.net.eval()
        self.head.eval()
        preds = []
        with torch.no_grad():
            for xb, _ in loader:
                feat = self.net(xb.to(self.device))
                preds.append(self.head(feat).cpu().numpy())
        preds = np.concatenate(preds, axis=0)
        return preds * self.scale + self.center

    def predict_targets(self, series, stride=1):
        """Return the ground-truth target aligned with predict()."""
        loader, ds = self._loader(series, stride, shuffle=False)
        ys = []
        with torch.no_grad():
            for _, yb in loader:
                ys.append(yb.numpy())
        return np.concatenate(ys, axis=0) * self.scale + self.center
