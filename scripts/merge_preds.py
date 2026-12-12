import os
import sys
import glob
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

PRED_DIR = "results/predictions"
MERGED = os.path.join(PRED_DIR, "preds_all.csv")


def json_mae(model):
    cand = sorted(glob.glob(f"results/{model}*_point.json"))
    if not cand:
        return None, None
    if len(cand) > 1:
        print(f"  [warn] {model}: multiple json files, using {os.path.basename(cand[-1])}")
    with open(cand[-1]) as f:
        d = json.load(f)
    return float(d["all"]["mae"]), os.path.basename(cand[-1])


def main():
    files = sorted(f for f in glob.glob(os.path.join(PRED_DIR, "*.csv"))
                   if os.path.basename(f) != "preds_all.csv")
    if not files:
        raise SystemExit(f"no csv under {PRED_DIR}; run the models with --save_preds first")

    frames = {}
    for f in files:
        frames[os.path.basename(f)[:-4]] = pd.read_csv(f, parse_dates=["target_time"])

    ref = frames[sorted(frames)[0]][["target_time", "y_true", "persistence", "subset"]].copy()

    print(f"{'model':18s} {'n':>7s}  {'MAE(csv)':>10s} {'MAE(json)':>10s} {'diff':>10s}  "
          f"{'max|dy_true|':>12s}  aligned")
    print("-" * 94)
    ok = True
    for name in sorted(frames):
        d = frames[name]
        aligned = (len(d) == len(ref)) and bool((d["target_time"].values == ref["target_time"].values).all())
        dy = float(np.abs(d["y_true"].values - ref["y_true"].values).max()) if len(d) == len(ref) else float("nan")
        m_csv = float(d["abs_err"].mean())
        m_js, _ = json_mae(name)
        diff = "n/a" if m_js is None else f"{m_csv - m_js:+.6f}"
        print(f"{name:18s} {len(d):7d}  {m_csv:10.6f} "
              f"{'n/a' if m_js is None else f'{m_js:10.6f}'} {diff:>10s}  {dy:12.2e}  {aligned}")
        if not aligned or (m_js is not None and abs(m_csv - m_js) > 1e-4):
            ok = False
    print("-" * 94)
    if not ok:
        print("[warn] row sets are misaligned or a MAE differs from the stored json")

    wide = ref.copy()
    for name in sorted(frames):
        wide[name] = frames[name]["y_pred"].values
    wide["abs_err_persistence"] = np.abs(wide["y_true"] - wide["persistence"])
    wide.to_csv(MERGED, index=False, encoding="utf-8")
    print(f"\n[saved] {MERGED}  shape={wide.shape}")
    print(f"        columns = {list(wide.columns)}")


if __name__ == "__main__":
    main()
