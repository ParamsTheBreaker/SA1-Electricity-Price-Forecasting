import numpy as np
from sklearn.linear_model import Ridge as SkRidge
from sklearn.metrics import mean_absolute_error
from .base import BasePointModel


def _l1_fit(A, b, alpha, n_iter=30, tol=1e-6):
    xm, ym = A.mean(0), b.mean()
    Ac = A - xm
    yc = b - ym
    p = Ac.shape[1]
    eye = alpha * np.eye(p)
    beta = np.linalg.solve(Ac.T @ Ac + eye, Ac.T @ yc)
    for _ in range(n_iter):
        resid = yc - Ac @ beta
        w = 1.0 / np.maximum(np.abs(resid), 1e-6)
        Aw = Ac * w[:, None]
        beta_new = np.linalg.solve(Ac.T @ Aw + eye, Aw.T @ yc)
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    return beta, xm, ym


class Ridge(BasePointModel):
    name = "ridge"

    def __init__(self, alphas=(0.1, 1, 10, 100), random_state=2024111609, criterion="l1"):
        self.alphas = alphas
        self.random_state = random_state
        self.criterion = criterion
        self.model = None
        self.best_alpha = None

    def _fit_one(self, alpha, X, y):
        if self.criterion == "l1":
            return _l1_fit(np.asarray(X, float), np.asarray(y, float), alpha)
        m = SkRidge(alpha=alpha).fit(X, y)
        return m, None, None

    def _predict_one(self, fitted, X):
        model, xm, ym = fitted
        if self.criterion == "l1":
            return (np.asarray(X, float) - xm) @ model + ym
        return model.predict(X)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        if X_val is None or y_val is None:
            self.best_alpha = self.alphas[len(self.alphas) // 2]
            self.model = self._fit_one(self.best_alpha, X_train, y_train)
            return self

        best_mae = np.inf
        for alpha in self.alphas:
            fitted = self._fit_one(alpha, X_train, y_train)
            mae = mean_absolute_error(y_val, self._predict_one(fitted, X_val))
            if mae < best_mae:
                best_mae = mae
                self.best_alpha = alpha

        self.model = self._fit_one(self.best_alpha, X_train, y_train)
        return self

    def predict(self, X):
        return self._predict_one(self.model, X)
