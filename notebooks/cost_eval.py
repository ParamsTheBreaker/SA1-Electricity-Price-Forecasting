import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.utils import set_style, save_fig

set_style()

PRED_DIR = "results/predictions"
OUT_CSV = "results/cost_ranking.csv"

CONFIGS = [
    ("TSMixer", "linear", os.path.join(PRED_DIR, "tsmixer.csv")),
    ("TSMixer", "quantile", os.path.join(PRED_DIR, "tsmixer_quantile.csv")),
    ("TiDE", "linear", os.path.join(PRED_DIR, "tide.csv")),
    ("TiDE", "quantile", os.path.join(PRED_DIR, "tide_quantile.csv")),
]
RATIOS = [1 / 9, 1 / 3, 1.0, 3.0, 9.0]
RATIO_LABEL = {1 / 9: "1:9", 1 / 3: "1:3", 1.0: "1:1", 3.0: "3:1", 9.0: "9:1"}
COLOR = {"TSMixer": "#e7298a", "TiDE": "#7570b3"}
STYLE = {"linear": "-", "quantile": "--"}
MARK = {"linear": "o", "quantile": "s"}


def q_columns(df):
    cols = [c for c in df.columns if c.startswith("pred_q")]
    qs = np.array(sorted(int(c.replace("pred_q", "")) / 100 for c in cols))
    ordered = [f"pred_q{int(round(q * 100))}" for q in qs]
    return qs, ordered


def interp_quantile(P, qs, q):
    if q <= qs[0]:
        return P[:, 0]
    if q >= qs[-1]:
        return P[:, -1]
    k = int(np.searchsorted(qs, q) - 1)
    w = (q - qs[k]) / (qs[k + 1] - qs[k])
    return P[:, k] * (1.0 - w) + P[:, k + 1] * w


def cost(y, yhat, r):
    e = y - yhat
    return float(np.mean(r * np.maximum(e, 0.0) + np.maximum(-e, 0.0)))


def load(configs):
    data = {}
    for model, head, path in configs:
        if not os.path.exists(path):
            print(f"[skip] missing {path}")
            continue
        d = pd.read_csv(path, parse_dates=["target_time"])
        qs, qcols = q_columns(d)
        if head == "quantile" and not qcols:
            print(f"[skip] {path} has no quantile columns")
            continue
        key = f"{model}-{head}"
        data[key] = dict(model=model, head=head, df=d, qs=qs, qcols=qcols)
        info = f"n={len(d)} q={qs.tolist()}" if qcols else f"n={len(d)} point only"
        print(f"[load] {key:20s} {info}")
        if qcols:
            P = d[qcols].to_numpy()
            bad = int(np.sum(np.any(np.diff(P, axis=1) < 0, axis=1)))
            print(f"       quantile crossing rows: {bad} ({100 * bad / len(d):.2f}%)")
    return data


def predict_for(entry, r):
    yhat_point = entry["df"]["y_pred"].to_numpy()
    if entry["head"] == "linear":
        return yhat_point
    q = r / (r + 1.0)
    P = entry["df"][entry["qcols"]].to_numpy()
    return interp_quantile(P, entry["qs"], q)


def main():
    data = load(CONFIGS)
    if not data:
        print("no prediction files found")
        return

    ref = next(iter(data.values()))["df"]
    y = ref["y_true"].to_numpy()
    base = ref["persistence"].to_numpy()

    rows = []
    for key, e in data.items():
        if len(e["df"]) != len(ref):
            print(f"[warn] {key} length {len(e['df'])} != {len(ref)}, skipped")
            continue
        row = {"config": key, "model": e["model"], "head": e["head"], "n": len(e["df"])}
        for r in RATIOS:
            c_model = cost(y, predict_for(e, r), r)
            c_base = cost(y, base, r)
            row[f"rcost_{RATIO_LABEL[r]}"] = c_model / c_base
            row[f"cost_{RATIO_LABEL[r]}"] = c_model
        rows.append(row)

    res = pd.DataFrame(rows).set_index("config")
    rcols = [f"rcost_{RATIO_LABEL[r]}" for r in RATIOS]

    for c in rcols:
        order = res[c].sort_values()
        print(f"  {c:14s} " + "  ".join(f"{k}({v:.3f})" for k, v in order.items()))

    res.to_csv(OUT_CSV)
    print(f"\n[saved] {OUT_CSV}")

    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    grid = np.logspace(np.log10(1 / 9), np.log10(9), 25)
    for key, e in data.items():
        vals = []
        for r in grid:
            vals.append(cost(y, predict_for(e, r), r) / cost(y, base, r))
        ax.plot(grid, vals, STYLE[e["head"]], color=COLOR[e["model"]], lw=1.6,
                marker=MARK[e["head"]], ms=3, label=key)
    ax.axhline(1.0, color="#4d4d4d", lw=1.0, ls=":", label="Persistence")
    ax.set_xscale("log")
    ax.set_xlabel("Cost ratio $c_u:c_o$ (log scale)")
    ax.set_ylabel("Cost relative to persistence")
    ax.legend(fontsize=7.5)
    ax.set_title("Decision cost of linear head vs quantile head")
    fig.tight_layout()
    save_fig(fig, "cost_ranking")


if __name__ == "__main__":
    main()
