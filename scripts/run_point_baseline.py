import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

# Allow running as: python scripts/run_point_baseline.py
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import load_all_splits
from src.metrics.point_metrics import evaluate_point, format_report
from src.models.naive import SeasonalNaive
from src.models.ridge import Ridge
from src.models.lightgbm import LightGBM
from src.utils import save_json

MODEL_REGISTRY = {
    "seasonal_naive": SeasonalNaive,
    "ridge": Ridge,
    "lightgbm": LightGBM,
}

def build_subsets(y_true):
    return {
        "negative": y_true < 0,
        "spike": y_true >= 1000,
        "normal": (y_true >= 0) & (y_true < 1000),
    }

def run_point_experiment(model_name, seed=2024111609, drop_head=0, save_preds=""):
    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    train, val, test, feature_cols = load_all_splits()

    # Target time = timestamp of the next row, computed before any slicing so the
    # scored rows line up with the window models (which start at seq_len).
    tgt_time = test["interval_start_AEST"].shift(-1)
    if drop_head:
        test = test.iloc[int(drop_head):].reset_index(drop=True)
        tgt_time = tgt_time.iloc[int(drop_head):].reset_index(drop=True)
        print(f"[align] dropped first {drop_head} test rows -> n={len(test)}")

    loss_name = {"seasonal_naive": "mae", "ridge": "mae(l1)", "lightgbm": "mae"}[model_name]

    if model_name == "seasonal_naive":
        model = SeasonalNaive()
        model.fit(None, None)
        y_pred = model.predict(test)
    else:
        X_tr = train[feature_cols].values
        y_tr = train["y_1"].values
        X_va = val[feature_cols].values
        y_va = val["y_1"].values
        X_te = test[feature_cols].values

        model = MODEL_REGISTRY[model_name]()
        model.fit(X_tr, y_tr, X_va, y_va)
        y_pred = model.predict(X_te)
        model.save(f"models/{model_name}")

    y_te = test["y_1"].values
    y_base = test["RRP"].values
    mask = np.isfinite(y_te) & np.isfinite(y_pred) & np.isfinite(y_base)
    n_drop = int((~mask).sum())
    if n_drop:
        print(f"[warn] dropped {n_drop} rows with NaN in y_true/y_pred")
    y_te, y_pred, y_base = y_te[mask], y_pred[mask], y_base[mask]
    y_time = tgt_time.to_numpy()[mask]

    res = evaluate_point(y_te, y_pred, build_subsets(y_te), baseline=y_base)
    print(format_report(res, title=f"[{model_name}] n={len(y_te)}  baseline=persistence"))
    res["model"] = model_name
    res["seed"] = seed
    res["config"] = {
        "model": model_name,
        "loss": loss_name,
        "exog": "full",
        "n_features": len(feature_cols),
        "features": list(feature_cols),
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "test_rows": int(len(y_te)),
        "seed": seed,
    }
    if model_name == "ridge":
        res["config"]["best_alpha"] = float(model.best_alpha)
        res["config"]["criterion"] = model.criterion
    if model_name == "lightgbm":
        res["config"]["best_iteration"] = int(model.model.best_iteration)
        res["config"]["num_boost_round"] = int(model.num_boost_round)
        res["config"]["early_stopping"] = int(model.early_stopping)
        res["config"]["params"] = {k: v for k, v in model.params.items()}

    if save_preds:
        label = np.where(y_te < 0, "negative", np.where(y_te >= 1000, "spike", "normal"))
        df_pred = pd.DataFrame({
            "target_time": y_time,
            "y_true": y_te,
            "y_pred": y_pred,
            "abs_err": np.abs(y_te - y_pred),
            "persistence": y_base,
            "abs_err_persistence": np.abs(y_te - y_base),
            "subset": label,
        })
        os.makedirs(save_preds, exist_ok=True)
        path = os.path.join(save_preds, f"{model_name}.csv")
        df_pred.round(6).to_csv(path, index=False, encoding="utf-8")
        print(f"[preds ] {len(df_pred)} rows -> {path}  (MAE={df_pred['abs_err'].mean():.6f})")

    save_json(res, f"results/{model_name}_point.json")
    return res

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--seed", type=int, default=2024111609)
    parser.add_argument("--drop_head", type=int, default=0,
                        help="drop the first N test rows to match the window models "
                             "(use 23 when run_dl_model.py keeps seq_len=24)")
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--save_preds", default="", metavar="DIR",
                        help="write per-row y_true/y_pred csv into this directory")
    args = parser.parse_args()
    if args.no_save:
        globals()["save_json"] = lambda res, path: print(f"[skip] {path}")
    run_point_experiment(args.model, seed=args.seed, drop_head=args.drop_head,
                         save_preds=args.save_preds)

if __name__ == "__main__":
    main()