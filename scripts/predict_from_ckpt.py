"""Run inference from saved checkpoints without any training.

Prerequisites: data/SA1_5min.csv and data/processed/ (build the latter with
`python -m src.data.processed`).

Usage:
    python scripts/predict_from_ckpt.py                       # all models/*.pt
    python scripts/predict_from_ckpt.py --ckpt models/tide.pt
    python scripts/predict_from_ckpt.py --ckpt models/dlinear.pt --save_preds results/predictions
"""
import os
import sys
import glob
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from run_dl_model import build_exog, build_model
from src.metrics.point_metrics import evaluate_point, format_report


def load_and_predict(path, save_preds="", verbose=True):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    args = argparse.Namespace(**ckpt["args"])

    data, feat_names, _ = build_exog(args.exog, args.exog_scaler, args.exog_clip)
    test, test_exog, test_time = data["test"]
    in_ch = int(ckpt["in_ch"])

    model = build_model(args, in_ch)
    model.net.load_state_dict(ckpt["state_dict"])
    if ckpt.get("head_state_dict"):
        model.head.load_state_dict(ckpt["head_state_dict"])
    model.center = float(ckpt["center"])
    model.scale = float(ckpt["scale"])

    preds_all = model.predict(test, stride=1, exog=test_exog)
    true = model.predict_targets(test, stride=1)[:, 0]
    if preds_all.ndim == 3:
        qlist = list(model.quantiles)
        qi = qlist.index(0.5) if 0.5 in qlist else len(qlist) // 2
        preds = preds_all[:, 0, qi]
    else:
        preds = preds_all[:, 0]

    subsets = {
        "negative": true < 0,
        "spike": true >= 1000,
        "normal": (true >= 0) & (true < 1000),
    }
    base = test[args.seq_len - 1: args.seq_len - 1 + len(preds)]
    res = evaluate_point(true, preds, subsets, baseline=base)

    tag = f"{ckpt['args']['model']}/{ckpt['args']['head']}"
    if verbose:
        print(format_report(res, title=f"[{os.path.basename(path)}] {tag} n={len(preds)}"))

    a = ckpt["args"]
    rtag = "res" if (not a["no_residual"] and a["model"] != "timesnet") else "lvl"
    ref = os.path.join("results", f"{a['model']}_{a['head']}_{a['loss']}_{a['exog']}_{rtag}"
                                   f"_s{a['seq_len']}_p{a['pred_len']}_st{a['train_stride']}"
                                   f"_e{a['epochs']}_point.json")
    if os.path.exists(ref):
        with open(ref) as f:
            stored = float(json.load(f)["all"]["mae"])
        print(f"  ckpt MAE={res['all']['mae']:.6f}  stored JSON MAE={stored:.6f}  "
              f"diff={res['all']['mae'] - stored:+.6f}")

    if save_preds:
        import pandas as pd
        os.makedirs(save_preds, exist_ok=True)
        label = np.where(true < 0, "negative", np.where(true >= 1000, "spike", "normal"))
        name = ckpt["args"]["model"] + ("" if ckpt["args"]["head"] == "linear" else "_quantile")
        pd.DataFrame({
            "target_time": test_time[args.seq_len: args.seq_len + len(preds)],
            "y_true": true,
            "y_pred": preds,
            "abs_err": np.abs(true - preds),
            "persistence": base,
            "abs_err_persistence": np.abs(true - base),
            "subset": label,
        }).round(6).to_csv(os.path.join(save_preds, f"{name}.csv"), index=False, encoding="utf-8")

    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", nargs="+", default=None,
                        help="checkpoint paths; defaults to every models/*.pt")
    parser.add_argument("--save_preds", default="", metavar="DIR")
    args = parser.parse_args()

    paths = args.ckpt or sorted(glob.glob("models/*.pt"))
    paths = [p for p in paths if p.endswith(".pt")]
    if not paths:
        raise SystemExit("no .pt checkpoint found; train with --save_ckpt first")

    print(f"[info] {len(paths)} checkpoint(s): {', '.join(paths)}")
    for p in paths:
        load_and_predict(p, save_preds=args.save_preds)
        print()


if __name__ == "__main__":
    main()
