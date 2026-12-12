import numpy as np
from .base import BasePointModel

class SeasonalNaive(BasePointModel):
    name = "seasonal_naive"

    def __init__(self, lag_col="lag_288_raw"):
        self.lag_col = lag_col

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        # No training needed
        return self

    def predict(self, X):
        if self.lag_col not in X.columns:
            raise KeyError(f"missing column '{self.lag_col}'; rerun src/data/processed.py")
        return X[self.lag_col].values

    def save(self, path):
        # No state to save
        pass

    @classmethod
    def load(cls, path):
        return cls()
