"""Model classes needed to unpickle fitted artifacts.

JointModel is the joint local-and-global ridge model: one global coefficient
vector gamma shared by every country, plus a local delta per country, with
the global penalty lambda_ and per-country penalties tau. It is fitted from
pooled cross-products rather than from the panels---see fitting.fit_joint.
"""
import numpy as np
from scipy.linalg import block_diag


class JointModel:
    def __init__(self, lambda_, tau):
        self.lambda_ = lambda_
        self.tau = tau

        self.gamma = None
        self.delta = None
        self.deltas = None

    def fit(self, ZZs, ZYs, n):
        K = len(ZZs)
        p = ZZs[0].shape[1]

        ZY = np.concatenate(ZYs).reshape(-1, 1)
        XY = np.sum(ZYs, axis=0, dtype=np.float64).reshape(-1, 1)

        XZ = np.matrix(np.concatenate(ZZs).T, dtype=np.float64)

        R = block_diag(
            *[
                np.linalg.inv(np.matrix(ZZs[c], dtype=np.float64) + n * self.tau[c] * np.eye(p))
                for c in range(K)
            ]
        )
        XX = np.sum(ZZs, axis=0, dtype=np.float64)
        gamma = np.linalg.inv(XX - XZ @ R @ XZ.T + n * self.lambda_ * np.eye(p)) @ (XY - XZ @ R @ ZY)
        self.delta = np.asarray(R @ (ZY - XZ.T @ gamma), dtype=np.float64).reshape(-1)
        self.gamma = np.asarray(gamma, dtype=np.float64).reshape(-1)
        self.deltas = np.split(self.delta, K)

    def predict_group(self, X, k):
        return np.asarray(X @ (self.gamma + self.deltas[k])).reshape(-1)

    def predict_full(self, Zs):
        X = np.concatenate(Zs)
        Z = block_diag(*Zs)
        return np.asarray(X @ self.gamma + Z @ self.delta).reshape(-1)

    def predict(self, Zs, group=None):
        if group is None:
            return self.predict_full(Zs)
        return self.predict_group(Zs, group)
