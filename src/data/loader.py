import pandas as pd

FEATURES_COLS = None

def get_feature_cols(df):
    cols = [c for c in df.columns
            if c.startswith(("lag_", "roll_", "diff_", "ratio_")) and not c.endswith("_raw")]
    cols += [c for c in ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "month_sin",
                         "month_cos", "is_weekend"] if c in df.columns]

    return cols

def load_split_features(split, path="data/processed"):
    df = pd.read_parquet(f"{path}/{split}_features.parquet")
    return df

def load_all_splits(path="data/processed"):
    train = load_split_features("train", path)
    val = load_split_features("val", path)
    test = load_split_features("test", path)
    features_cols = get_feature_cols(train)
    return train, val, test, features_cols