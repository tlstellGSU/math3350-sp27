"""
common.metrics

Reusable metrics for time series (SIR, PK, etc.).
"""

from __future__ import annotations
import numpy as np

def auc_trapz(t, y) -> float:
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # renamed in NumPy 2.0
    return float(trapezoid(y, t))

def argmax_time(t, y):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    idx = int(np.argmax(y))
    return float(t[idx]), float(y[idx])

def rmse(y_pred, y_true) -> float:
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    return float(np.sqrt(np.mean((y_pred - y_true)**2)))

def mae(y_pred, y_true) -> float:
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    return float(np.mean(np.abs(y_pred - y_true)))

def r2_score(y_pred, y_true) -> float:
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    ss_res = float(np.sum((y_true - y_pred)**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true))**2))
    return float(1.0 - ss_res/ss_tot) if ss_tot != 0 else float("nan")
