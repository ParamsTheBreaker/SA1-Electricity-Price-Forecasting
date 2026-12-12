import numpy as np
from scipy import stats


def loss_differential(y_true, pred_a, pred_b):
    y_true = np.asarray(y_true, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    return np.abs(y_true - a) - np.abs(y_true - b)


def dm_test(d, h=12):
    d = np.asarray(d, dtype=float)
    if d.ndim != 1:
        raise ValueError(f"d must be 1-D, got {d.ndim}-D")
    if not np.isfinite(d).all():
        raise ValueError("loss differential contains NaN/inf; filter them before testing")
    n = d.size
    if n < h + 2:
        return float("nan"), float("nan")
    mean_d = d.mean()
    gamma = np.empty(h + 1)
    for k in range(h + 1):
        gamma[k] = np.mean((d[k:] - mean_d) * (d[:n - k] - mean_d))
    long_run_var = gamma[0] + 2.0 * sum((1.0 - k / (h + 1)) * gamma[k] for k in range(1, h + 1))
    if not np.isfinite(long_run_var):
        return float("nan"), float("nan")
    if long_run_var <= 0:
        if abs(mean_d) < 1e-12:
            return 0.0, 1.0
        return float(np.sign(mean_d) * np.inf), 0.0
    stat = mean_d / np.sqrt(long_run_var / n)
    p = 2.0 * stats.norm.sf(abs(stat))
    return float(stat), float(p)
