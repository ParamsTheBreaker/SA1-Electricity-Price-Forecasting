import json
import os
import pandas as pd
import numpy as np

path = "data/splits"

sa1 = pd.read_csv("data/SA1_5min.csv", parse_dates=["interval_start_AEST"])
sa1["interval_start_AEST"] = pd.to_datetime(sa1["interval_start_AEST"])
sa1["year"] = sa1["interval_start_AEST"].dt.year

# 依据年份划分训练、验证、测试集
# 训练：22、23，验证：24，测试：25
splits = {
    "train" : {"start" : "2022-01-01", "end" : "2023-12-31 23:59:59"},
    "val" : {"start" : "2024-01-01", "end" : "2024-12-31 23:59:59"},
    "test" : {"start" : "2025-01-01", "end" : "2025-12-31 23:59:59"}
}

os.makedirs("data/splits", exist_ok=True)
with open("data/splits/time_splits.json", "w") as f:
    json.dump(splits, f, indent=2)


# 根据划分结构json对数据上类别
# 方便后续基于类别名称进行划分
def assign_split(ts):
    for name, r in splits.items():
        if pd.Timestamp(r["start"]) <= ts <= pd.Timestamp(r["end"]):
            return name
    return None

sa1["split"] = sa1["interval_start_AEST"].apply(assign_split)


# 添加滞后特征，用于强化局部感受
def add_lag_features(df, price_col="RRP"):
    df = df.sort_values("interval_start_AEST").copy()
    s = df[price_col]

    # Lag features: 5min, 1h, 1d, 1w
    for lag in [1, 12, 288, 2016]:
        df[f"lag_{lag}"] = s.shift(lag)
    df["lag_0"] = s

    # Rolling stats: only past data, no center
    for w in [12, 288]:
        df[f"roll_mean_{w}"] = s.shift(1).rolling(w).mean()
        df[f"roll_std_{w}"]  = s.shift(1).rolling(w).std()
        df[f"roll_max_{w}"]  = s.shift(1).rolling(w).max()
        df[f"roll_min_{w}"]  = s.shift(1).rolling(w).min()

    # Diff and ratio vs yesterday same time
    df["diff_288"] = s - s.shift(288)
    df["ratio_288"] = s / s.shift(288).replace(0, pd.NA)

    return df

sa1 = add_lag_features(sa1)


# 添加时间位置编码特征，采取sin / cos编码
def add_calendar_features(df, time_col="interval_start_AEST"):
    t = pd.to_datetime(df[time_col])
    df["hour"] = t.dt.hour
    df["weekday"] = t.dt.dayofweek
    df["month"] = t.dt.month
    df["is_weekend"] = (t.dt.dayofweek >= 5).astype(int)

    # Cyclical encoding
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["weekday_sin"] = np.sin(2 * np.pi * df["weekday"] / 7)
    df["weekday_cos"] = np.cos(2 * np.pi * df["weekday"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    return df

sa1 = add_calendar_features(sa1)

# 1-step target
sa1["y_1"] = sa1["RRP"]

# 12-step (1 hour) direct multi-step targets
for h in [1, 12, 24]:
    sa1[f"y_{h}"] = sa1["RRP"].shift(-h)

# 处理由于滞后特征构造产生的缺失值
feature_cols = [c for c in sa1.columns if c.startswith(("lag_", "roll_", "diff_", "ratio_"))
                or c in ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
                         "month_sin", "month_cos", "is_weekend", "is_holiday"]]

for c in [c for c in feature_cols if c.startswith("lag_")]:
    sa1[f"{c}_raw"] = sa1[c]

# Train: drop rows with NaN in features or target
train = sa1[sa1["split"] == "train"].dropna(subset=feature_cols + ["y_1"]).copy()
val   = sa1[sa1["split"] == "val"].copy()
test  = sa1[sa1["split"] == "test"].copy()

# For val/test, forward fill feature NaNs (only from past within each split)
for df in [val, test]:
    df[feature_cols] = df[feature_cols].ffill()


# 归一化
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(train[feature_cols])

train[feature_cols] = scaler.transform(train[feature_cols])
val[feature_cols]   = scaler.transform(val[feature_cols])
test[feature_cols]  = scaler.transform(test[feature_cols])

# Save scaler for reproducibility
import joblib
joblib.dump(scaler, "data/processed/feature_scaler.pkl")

os.makedirs("data/processed", exist_ok=True)

# Save full dataframe with features and split labels
sa1.to_parquet("data/processed/sa1_with_features.parquet", index=False)

# Save split-specific tables for ML baselines
for name, df in [("train", train), ("val", val), ("test", test)]:
    df.to_parquet(f"data/processed/{name}_features.parquet", index=False)
    print(f"{name}: {len(df)} rows, {len(feature_cols)} features")