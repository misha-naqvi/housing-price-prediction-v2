"""Kernel Ridge Regression implemented from scratch.

Solves (K + alpha * I) a = y for the dual coefficients a, where K is the
kernel matrix over the training data. Supports linear, polynomial and RBF
kernels. Follows the scikit-learn estimator interface (fit / predict /
get_params / set_params) so it can sit inside a Pipeline.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class KernelRidgeRegressorScratch(BaseEstimator, RegressorMixin):
    def __init__(self, kernel="poly", degree=3, sigma=1.0, alpha=1.0):
        self.kernel = kernel
        self.degree = degree
        self.sigma = sigma
        self.alpha = alpha

    def _kernel_matrix(self, A, B):
        if self.kernel == "linear":
            return A @ B.T
        if self.kernel == "poly":
            return (1.0 + A @ B.T) ** self.degree
        if self.kernel == "rbf":
            a_sq = np.sum(A ** 2, axis=1)[:, None]
            b_sq = np.sum(B ** 2, axis=1)[None, :]
            dist_sq = np.maximum(a_sq + b_sq - 2.0 * (A @ B.T), 0.0)
            return np.exp(-dist_sq / (2.0 * self.sigma ** 2))
        raise ValueError(f"Unknown kernel: {self.kernel}")

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.X_train_ = X
        K = self._kernel_matrix(X, X)
        n = K.shape[0]
        self.dual_coef_ = np.linalg.solve(K + self.alpha * np.eye(n), y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        K = self._kernel_matrix(X, self.X_train_)
        return K @ self.dual_coef_
