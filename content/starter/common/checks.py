"""
common.checks

Small, dependency-light verification utilities used throughout the course.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence, Tuple
import numpy as np

def max_conservation_error(S, I, R, N: float) -> float:
    """Return max_t |(S+I+R) - N|."""
    S = np.asarray(S, dtype=float)
    I = np.asarray(I, dtype=float)
    R = np.asarray(R, dtype=float)
    return float(np.max(np.abs((S + I + R) - float(N))))

def check_nonnegativity(*arrays, tol: float = 1e-12) -> Tuple[bool, Sequence[float]]:
    """
    Check that all entries are >= -tol. Returns (ok, mins).
    mins is a list of minimum values from each array.
    """
    mins = [float(np.min(np.asarray(a, dtype=float))) for a in arrays]
    return (min(mins) >= -tol), mins

def relative_error(a, b, eps: float = 1e-12) -> float:
    """Relative L2 error ||a-b|| / (||b||+eps)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + eps))

def max_abs_error(a, b) -> float:
    """Max absolute error max |a-b|."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)))

@dataclass
class ConvergenceResult:
    grid: Sequence[float]
    errors: Sequence[float]

    def observed_order(self) -> Sequence[float]:
        """
        Observed order between successive refinements:
        p_i = log(e_i/e_{i+1}) / log(h_i/h_{i+1})
        """
        h = np.asarray(self.grid, dtype=float)
        e = np.asarray(self.errors, dtype=float)
        if len(h) < 2:
            return []
        p = []
        for i in range(len(h) - 1):
            if e[i+1] == 0 or h[i+1] == 0:
                p.append(float("nan"))
            else:
                p.append(float(np.log(e[i]/e[i+1]) / np.log(h[i]/h[i+1])))
        return p
