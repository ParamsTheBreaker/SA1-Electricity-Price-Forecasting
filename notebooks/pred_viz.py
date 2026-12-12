import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from src.utils import set_style, save_fig
from src.metrics.dm import dm_test, loss_differential

set_style()

PRED_PATH = "results/predictions/preds_all.csv"
OUT_CSV = "results/pred_metrics.csv"

MODELS = ["ridge", "lightgbm", "tide", "tsmixer"]
LABEL = {
    "ridge": "Ridge",
    "lightgbm": "LightGBM",
    "tide": "TiDE",
    "tsmixer": "TSMixer",
}
COLOR = {
    "ridge": "#1b9e77",
    "lightgbm": "#d95f02",
    "tide": "#7570b3",
    "tsmixer": "#e7298a",
}
BASE_LABEL = "Persistence"
BASE_COLOR = "#4d4d4d"
SUBSETS = ["negative", "spike", "normal"]
SUBSET_LABEL = {"negative": "Negative", "spike": "Spike", "normal": "Normal"}

df = pd.read_csv(PRED_PATH, parse_dates=["target_time"])
y = df["y_true"].to_numpy()
base = df["persistence"].to_numpy()
abs_base = np.abs(y - base)
t = df["target_time"]
subset = df["subset"].to_numpy()

print(f"loaded {len(df)} rows  {t.min()} -> {t.max()}")
print("subset counts:", pd.Series(subset).value_counts().to_dict())
print(f"persistence MAE = {abs_base.mean():.3f}")


def build_metrics():
    rows = []
    for m in MODELS:
        pred = df[m].to_numpy()
        e = np.abs(y - pred)
        stat, p = dm_test(loss_differential(y, pred, base))
        row = {"model": m, "mae": e.mean(), "rmae": e.mean() / abs_base.mean(),
               "dm_stat": stat, "dm_p": p, "n": len(y)}
        for s in SUBSETS:
            mk = subset == s
            row[f"mae_{s}"] = e[mk].mean()
            row[f"rmae_{s}"] = e[mk].mean() / abs_base[mk].mean() if mk.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


metrics = build_metrics()
print("\n" + metrics.round(4).to_string())
metrics.to_csv(OUT_CSV)
print(f"\n[saved] {OUT_CSV}")


def fig_overlay(w0="2025-10-07", w1="2025-10-10"):
    w = df[(t >= w0) & (t < w1)]
    fig, axes = plt.subplots(len(MODELS), 1, figsize=(9.0, 1.7 * len(MODELS)), sharex=True)
    for ax, m in zip(axes, MODELS):
        ax.plot(w["target_time"], w["y_true"], color="black", lw=1.1, label="Actual", zorder=3)
        ax.plot(w["target_time"], w["persistence"], color=BASE_COLOR, lw=0.9, ls="--",
                label=BASE_LABEL, zorder=2, alpha=0.85)
        ax.plot(w["target_time"], w[m], color=COLOR[m], lw=1.0, alpha=0.9,
                label=LABEL[m], zorder=4)
        ax.axhline(0, color="gray", lw=0.6, ls=":")
        ax.set_ylabel("RRP (\\$/MWh)")
        ax.legend(loc="upper left", fontsize=7, ncol=3, framealpha=0.9)
        ax.text(0.995, 0.06, f"MAE={np.mean(np.abs(w['y_true'] - w[m])):.1f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
                bbox=dict(fc="white", ec="0.7", alpha=0.9, pad=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    axes[-1].xaxis.set_major_locator(mdates.HourLocator(interval=12))
    axes[-1].set_xlabel("Time (AEST, 2025)")
    plt.setp(axes[-1].get_xticklabels(), rotation=30, ha="right")
    fig.suptitle(f"Actual vs predicted, {w0} to {w1} (5-min resolution)", y=0.995)
    fig.tight_layout()
    return save_fig(fig, "pred_overlay_3day")


def fig_spike(w0="2025-12-28 18:00", w1="2025-12-29 04:00"):
    w = df[(t >= w0) & (t < w1)]
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    ax.plot(w["target_time"], w["y_true"], color="black", lw=1.3, marker="o", ms=2.0,
            label="Actual", zorder=5)
    for m in MODELS:
        ax.plot(w["target_time"], w[m], color=COLOR[m], lw=1.1, alpha=0.9,
                label=LABEL[m], zorder=3)
    ax.set_yscale("symlog", linthresh=100)
    ax.set_ylabel("RRP (\\$/MWh, symlog)")
    ax.set_xlabel("Time (AEST)")
    ax.legend(loc="upper left", fontsize=7.5, ncol=3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_title("Spike event around 2025-12-28 22:40 (actual = 20,300 \\$/MWh)")
    fig.tight_layout()
    return save_fig(fig, "pred_spike_zoom")


def fig_hour():
    hr = t.dt.hour.to_numpy()
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.plot(range(24), [abs_base[hr == h].mean() for h in range(24)],
            color=BASE_COLOR, lw=1.6, ls="--", marker="o", ms=3, label=BASE_LABEL)
    for m in MODELS:
        e = np.abs(y - df[m].to_numpy())
        ax.plot(range(24), [e[hr == h].mean() for h in range(24)],
                color=COLOR[m], lw=1.4, marker="o", ms=3, label=LABEL[m])
    ax.set_xlabel("Hour of day (AEST)")
    ax.set_ylabel("MAE (\\$/MWh)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(fontsize=7.5)
    ax.set_title("Mean absolute error by hour of day, 2025 test set")
    fig.tight_layout()
    return save_fig(fig, "pred_mae_by_hour")


def fig_subset():
    names = [BASE_LABEL] + [LABEL[m] for m in MODELS]
    vals = {s: [abs_base[subset == s].mean()] +
               [np.abs(y[subset == s] - df[m].to_numpy()[subset == s]).mean() for m in MODELS]
            for s in SUBSETS}
    x = np.arange(len(SUBSETS))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    for i, nm in enumerate(names):
        ax.bar(x + (i - (len(names) - 1) / 2) * w,
               [vals[s][i] for s in SUBSETS], width=w,
               color=(BASE_COLOR if i == 0 else COLOR[MODELS[i - 1]]),
               label=nm, edgecolor="white", lw=0.4)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{SUBSET_LABEL[s]} (n={int((subset == s).sum())})" for s in SUBSETS])
    ax.set_ylabel("MAE (\\$/MWh, log scale)")
    ax.legend(fontsize=7, ncol=3)
    ax.set_title("MAE by price regime (baseline = persistence)")
    fig.tight_layout()
    return save_fig(fig, "pred_subset_mae")


if __name__ == "__main__":
    fig_overlay()
    fig_spike()
    fig_hour()
    fig_subset()
