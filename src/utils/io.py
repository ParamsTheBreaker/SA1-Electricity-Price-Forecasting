import os
import json
import pandas as pd


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_json(obj, path):
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
    print(f"[saved] {path}")


def save_csv(df, path, index=False):
    ensure_dir(os.path.dirname(path) or ".")
    df.to_csv(path, index=index, encoding="utf-8")
    print(f"[saved] {path}")