import lightgbm as lgb
from .base import BasePointModel

class LightGBM(BasePointModel):
    name = "lightgbm"

    def __init__(self, params=None, num_boost_round=2000, early_stopping=100):
        self.params = params or {
            "objective": "mae",
            "metric": "mae",
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_data_in_leaf": 50,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "verbose": -1,
            "seed": 2024111609,
        }
        self.num_boost_round = num_boost_round
        self.early_stopping = early_stopping
        self.model = None

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        dtrain = lgb.Dataset(X_train, label=y_train)
        if X_val is not None:
            dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
            self.model = lgb.train(
                self.params, dtrain,
                num_boost_round=self.num_boost_round,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(self.early_stopping),
                           lgb.log_evaluation(100)],
            )
        else:
            self.model = lgb.train(
                self.params, dtrain,
                num_boost_round=self.num_boost_round,
            )
        return self

    def predict(self, X):
        return self.model.predict(X)

    def save(self, path):
        self.model.save_model(path + ".txt")

    @classmethod
    def load(cls, path):
        obj = cls()
        obj.model = lgb.Booster(model_file=path + ".txt")
        return obj
