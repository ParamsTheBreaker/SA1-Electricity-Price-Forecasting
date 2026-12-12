import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import pandas as pd
import torch

from src.models.timesnet import TimesNetModel
from src.models.dlinear import DLinear
from src.models.tide import TiDE
from src.models.tsmixer import TSMixer
from src.metrics.point_metrics import evaluate_point, format_report
from src.data.loader import get_feature_cols
from src.utils import save_json

CAL_COLS = ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
            "month_sin", "month_cos", "is_weekend"]

MODEL_CHOICES = ["timesnet", "dlinear", "tide", "tsmixer"]

# lag_2016 needs 7 days of history
WARMUP = 2016


def preview_periods(series, seq_len, top_k):
    n = max(1, min(2000, len(series) - seq_len))
    idx = np.linspace(0, len(series) - seq_len - 1, n).astype(int)
    w = series[idx[:, None] + np.arange(seq_len)].astype(np.float64)
    med = np.median(series)
    iqr = np.percentile(series, 75) - np.percentile(series, 25)
    w = (w - med) / (iqr if iqr > 0 else 1.0)
    f = np.abs(np.fft.rfft(w, axis=1)).mean(0)
    f[0] = 0.0
    tk = np.argsort(-f)[:top_k]
    return tk, np.maximum(1, seq_len // (tk + 1))


def build_exog(mode, scaler="robust", clip=8.0):
    """Return {split: (series, exog, time)}, feature names and a description string.

    mode: "none" (price only), "cal" (calendar only), "full" (all engineered features).
    """
    df = pd.read_parquet("data/processed/sa1_with_features.parquet")
    df = df.sort_values("interval_start_AEST").reset_index(drop=True)
    all_feats = get_feature_cols(df)

    if mode == "none":
        feats = []
    elif mode == "cal":
        feats = [c for c in CAL_COLS if c in df.columns]
    elif mode == "full":
        feats = list(all_feats)
    else:
        raise ValueError(f"unknown exog mode: {mode}")

    n_rows = len(df)
    if feats:
        F = df[feats].astype("float64").ffill().bfill()
        F = np.nan_to_num(F.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    else:
        F = np.zeros((n_rows, 0))

    series_all = df["RRP"].to_numpy(dtype=np.float64)
    split = df["split"].to_numpy()

    train_idx = np.where(split == "train")[0]
    stat_rows = train_idx[train_idx >= train_idx[0] + WARMUP]
    if F.shape[1]:
        if scaler == "robust":
            med = np.median(F[stat_rows], axis=0)
            q75, q25 = np.percentile(F[stat_rows], [75, 25], axis=0)
            sd = q75 - q25
        else:
            med = F[stat_rows].mean(axis=0)
            sd = F[stat_rows].std(axis=0)
        sd = np.where((~np.isfinite(sd)) | (sd <= 1e-8), 1.0, sd)
        med = np.where(np.isfinite(med), med, 0.0)
        F = (F - med) / sd
        if clip:
            F = np.clip(F, -clip, clip)

    out = {}
    for name in ["train", "val", "test"]:
        rows = np.where(split == name)[0]
        if name == "train":
            # drop only the contiguous warmup block; mid-series gaps are forward filled
            rows = rows[rows >= rows[0] + WARMUP]
        times = df["interval_start_AEST"].to_numpy()[rows]
        out[name] = (series_all[rows], F[rows] if F.shape[1] else None, times)

    info = (f"mode={mode} n_exog={len(feats)} scaler={scaler} clip={clip} "
            f"rows: train={len(out['train'][0])} val={len(out['val'][0])} test={len(out['test'][0])}")
    return out, feats, info


def ckpt_path(model_name, head):
    suffix = "" if head == "linear" else f"_{head}"
    return os.path.join("models", f"{model_name}{suffix}.pt")


def save_checkpoint(path, model, args, in_ch, feat_names):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.net.state_dict().items()},
        "head_state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
        "center": float(model.center),
        "scale": float(model.scale),
        "in_ch": int(in_ch),
        "feature_names": list(feat_names or []),
        "args": vars(args),
    }, path)


def build_model(args, in_ch):
    q = None
    if args.head == "quantile":
        q = tuple(float(x) for x in args.quantiles.split(","))
    common = dict(seq_len=args.seq_len, pred_len=args.pred_len, lr=args.lr,
                  batch_size=args.batch_size, epochs=args.epochs,
                  patience=args.patience, train_stride=args.train_stride,
                  val_stride=args.val_stride, weight_decay=args.weight_decay,
                  loss=args.loss)
    deep = dict(common, residual=not args.no_residual)
    if args.model == "timesnet":
        return TimesNetModel(
            top_k=args.top_k, d_model=args.d_model, e_layers=args.e_layers,
            head=args.head, in_ch=in_ch,
            fixed_period=[args.fixed_period] if args.fixed_period > 0 else None,
            **common)
    if args.model == "dlinear":
        return DLinear(in_ch=in_ch, kernel_size=args.kernel_size, **deep)
    if args.model == "tsmixer":
        return TSMixer(in_ch=in_ch, d_model=args.d_model, e_layers=args.e_layers,
                       dropout=args.dropout, quantiles=q, **deep)
    if args.model == "tide":
        inorm = {"auto": None, "on": True, "off": False}[args.internal_norm]
        return TiDE(n_mark=max(1, in_ch - 1), d_model=args.d_model, d_ff=args.d_ff,
                    e_layers=args.e_layers, d_layers=args.d_layers,
                    dropout=args.dropout, internal_norm=inorm, quantiles=q, **deep)
    raise ValueError(f"unknown model: {args.model}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="dlinear", choices=MODEL_CHOICES)
    parser.add_argument("--head", default="linear", choices=["linear", "quantile"])
    parser.add_argument("--quantiles", default="0.1,0.5,0.9")
    parser.add_argument("--loss", default="mae", choices=["mae", "huber", "mse"])
    parser.add_argument("--seq_len", type=int, default=24)
    parser.add_argument("--pred_len", type=int, default=1)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--fixed_period", type=int, default=0)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--d_ff", type=int, default=128)
    parser.add_argument("--d_layers", type=int, default=1)
    parser.add_argument("--e_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--kernel_size", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--train_stride", type=int, default=1)
    parser.add_argument("--val_stride", type=int, default=4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2024111609)
    parser.add_argument("--exog", default="full", choices=["none", "cal", "full"])
    parser.add_argument("--exog_scaler", default="robust", choices=["robust", "standard"])
    parser.add_argument("--exog_clip", type=float, default=8.0)
    parser.add_argument("--no_exog", action="store_true")
    parser.add_argument("--no_residual", action="store_true")
    parser.add_argument("--internal_norm", default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--save_preds", default="", metavar="DIR")
    parser.add_argument("--save_ckpt", action="store_true",
                        help="save trained weights to models/<model>[_quantile].pt")
    parser.add_argument("--load_ckpt", default="", metavar="PATH",
                        help="load weights from a .pt file instead of training")
    args = parser.parse_args()

    if args.no_exog:
        args.exog = "none"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data, feat_names, info = build_exog(args.exog, args.exog_scaler, args.exog_clip)
    train, train_exog, _ = data["train"]
    val, val_exog, _ = data["val"]
    test, test_exog, test_time = data["test"]
    in_ch = 1 + (0 if train_exog is None else train_exog.shape[1])

    model = build_model(args, in_ch)
    n_param = sum(p.numel() for p in model.net.parameters())
    print(f"[config] model={args.model} seq_len={args.seq_len} pred_len={args.pred_len} in_ch={in_ch} "
          f"stride={args.train_stride}/val{args.val_stride} epochs={args.epochs} patience={args.patience} "
          f"loss={args.loss} wd={args.weight_decay} lr={args.lr} bs={args.batch_size} "
          f"residual={not args.no_residual} internal_norm={args.internal_norm}")
    print(f"[exog  ] {info}")
    if args.exog == "full":
        print(f"[exog  ] features = {feat_names}")
    print(f"[net   ] params={n_param:,}  device={model.device}")
    print(f"[data  ] train_windows={max(0, (len(train) - args.seq_len - args.pred_len) // args.train_stride + 1)} "
          f"test_windows={max(0, len(test) - args.seq_len - args.pred_len + 1)}")
    if args.model == "timesnet":
        if args.fixed_period > 0:
            per = [args.fixed_period]
            print(f"[period] fixed period={per} 2D_shape(HxW)={args.seq_len // per[0]}x{per[0]}")
        else:
            freq_idx, per = preview_periods(train, args.seq_len, args.top_k)
            print(f"[period] top_freq={freq_idx.tolist()} period={per.tolist()}")

    if args.load_ckpt:
        # skip training entirely: rebuild the identical architecture and restore weights
        ckpt = torch.load(args.load_ckpt, map_location=model.device, weights_only=True)
        model.net.load_state_dict(ckpt["state_dict"])
        if ckpt.get("head_state_dict"):
            model.head.load_state_dict(ckpt["head_state_dict"])
        model.center = float(ckpt["center"])
        model.scale = float(ckpt["scale"])
        print(f"[ckpt  ] loaded {args.load_ckpt} "
              f"(trained as {ckpt['args']['model']}/{ckpt['args']['head']})")
    else:
        model.fit(train, val, train_exog, val_exog)
        if isinstance(model, DLinear):
            used = model.channel_usage(names=feat_names, top=5)
            print("[dlinear] channel_mix top-5 = " +
                  ", ".join(f"{n}:{w:+.3f}" for n, w in used))
        if args.save_ckpt:
            path = ckpt_path(args.model, args.head)
            save_checkpoint(path, model, args, in_ch, feat_names)
            print(f"[ckpt  ] saved {path}")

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
    print(format_report(res, title=f"[{args.model}] n={len(preds)}  baseline=persistence"))
    res["config"] = dict(model=args.model, seq_len=args.seq_len, pred_len=args.pred_len,
                         in_ch=in_ch, exog=args.exog, loss=args.loss, lr=args.lr,
                         batch_size=args.batch_size, weight_decay=args.weight_decay,
                         train_stride=args.train_stride, epochs=args.epochs,
                         residual=not args.no_residual, seed=args.seed)

    if args.save_preds:
        tgt_time = test_time[args.seq_len: args.seq_len + len(preds)]
        label = np.where(true < 0, "negative", np.where(true >= 1000, "spike", "normal"))
        df_pred = pd.DataFrame({
            "target_time": tgt_time,
            "y_true": true,
            "y_pred": preds,
            "abs_err": np.abs(true - preds),
            "persistence": base,
            "abs_err_persistence": np.abs(true - base),
            "subset": label,
        })
        if preds_all.ndim == 3:
            for k, qq in enumerate(model.quantiles):
                df_pred[f"pred_q{int(round(qq * 100))}"] = preds_all[:, 0, k]
        os.makedirs(args.save_preds, exist_ok=True)
        suffix = "" if args.head == "linear" else f"_{args.head}"
        path = os.path.join(args.save_preds, f"{args.model}{suffix}.csv")
        df_pred.round(6).to_csv(path, index=False, encoding="utf-8")
        print(f"[preds ] {len(df_pred)} rows -> {path}  (MAE={df_pred['abs_err'].mean():.6f})")

    if args.no_save:
        print("[skip] --no_save")
        return

    rtag = "res" if (not args.no_residual and args.model != "timesnet") else "lvl"
    name = (f"{args.model}_{args.head}_{args.loss}_{args.exog}_{rtag}_s{args.seq_len}"
            f"_p{args.pred_len}_st{args.train_stride}_e{args.epochs}")
    if args.model == "timesnet":
        name += f"_k{args.top_k}_fp{args.fixed_period}"
    save_json(res, f"results/{name}_point.json")
    print(res)


if __name__ == "__main__":
    main()
