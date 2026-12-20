"""
common.plotting

Light helpers to reduce plotting boilerplate.
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

def plot_timeseries(t, series, labels=None, title=None, xlabel="Time", ylabel=None):
    """
    Plot one or more time series.

    Parameters
    ----------
    t : array-like
    series : array-like or list[array-like]
        Each series must have len(series[k]) == len(t).
    labels : list[str] | None
    """
    t = np.asarray(t)
    if not isinstance(series, (list, tuple)):
        series = [series]

    plt.figure()
    for k, y in enumerate(series):
        lab = labels[k] if labels is not None else None
        plt.plot(t, np.asarray(y), label=lab)

    plt.xlabel(xlabel)
    if ylabel is not None:
        plt.ylabel(ylabel)
    if title is not None:
        plt.title(title)
    if labels is not None:
        plt.legend()
    plt.tight_layout()

def plot_phase(x, y, xlabel="x", ylabel="y", title=None):
    plt.figure()
    plt.plot(np.asarray(x), np.asarray(y))
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if title is not None:
        plt.title(title)
    plt.tight_layout()

def add_markers(x, y, marker="o"):
    plt.scatter(x, y, marker=marker)
