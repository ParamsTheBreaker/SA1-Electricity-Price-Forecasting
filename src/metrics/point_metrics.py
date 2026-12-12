# src/metrics/point_metrics.py
import numpy as np

from .dm import dm_test, loss_differential


def _as_finite(name, arr):
    a = np.asarray(arr, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got {a.ndim}-D")
    bad = ~np.isfinite(a)
    if bad.any():
        raise ValueError(f"{name} contains {int(bad.sum())} NaN/inf; filter them before scoring")
    return a


def mae(y_true, y_pred):
    y_true = _as_finite("y_true", y_true)
    y_pred = _as_finite("y_pred", y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def _block(y_true, y_pred, baseline=None, dm_lag=12):
    out = {"mae": mae(y_true, y_pred), "n": int(np.asarray(y_true).size)}
    if baseline is None:
        out["rmae"] = float("nan")
        out["dm_stat"] = float("nan")
        out["dm_p"] = float("nan")
        return out
    base_mae = mae(y_true, baseline)
    out["rmae"] = out["mae"] / base_mae if base_mae > 0 else float("nan")
    stat, p = dm_test(loss_differential(y_true, y_pred, baseline), h=dm_lag)
    out["dm_stat"] = stat
    out["dm_p"] = p
    return out


def evaluate_point(y_true, y_pred, subsets=None, baseline=None, dm_lag=12):
    """
    y_true, y_pred: 1D arrays
    subsets: dict of boolean masks, e.g. {"normal": ..., "negative": ..., "spike": ...}
    baseline: 1D array, persistence forecast on the same rows; enables rmae and dm tests
    """
    y_true = _as_finite("y_true", y_true)
    y_pred = _as_finite("y_pred", y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: y_true{y_true.shape} vs y_pred{y_pred.shape}")
    base = None if baseline is None else _as_finite("baseline", baseline)
    if base is not None and base.shape != y_true.shape:
        raise ValueError(f"shape mismatch: baseline{base.shape} vs y_true{y_true.shape}")

    out = {"all": _block(y_true, y_pred, base, dm_lag)}
    if subsets:
        for name, mask in subsets.items():
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != y_true.shape:
                raise ValueError(
                    f"subset '{name}' mask shape {mask.shape} does not match labels {y_true.shape}")
            if mask.sum() == 0:
                out[name] = {"mae": float("nan"), "n": 0, "rmae": float("nan"),
                             "dm_stat": float("nan"), "dm_p": float("nan")}
                continue
            out[name] = _block(y_true[mask], y_pred[mask],
                               None if base is None else base[mask], dm_lag)
    return out


def format_report(res, title=""):
    lines = [title] if title else []
    lines.append(f"  {'subset':10s} {'n':>7s} {'MAE':>9s} {'rMAE':>8s} {'DM':>8s} {'p':>8s}")
    for k, v in res.items():
        lines.append(f"  {k:10s} {v['n']:7d} {v['mae']:9.3f} {v['rmae']:8.4f} "
                     f"{v['dm_stat']:8.2f} {v['dm_p']:8.4f}")
    return "\n".join(lines)
