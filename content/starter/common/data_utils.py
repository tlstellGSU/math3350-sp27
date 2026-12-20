"""
common.data_utils

Light utilities for reading/writing tabular data and saving results.
"""

from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def save_json(obj, path: str | Path):
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")

def load_json(path: str | Path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))

def save_csv(df: pd.DataFrame, path: str | Path, index: bool = False):
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=index)

def load_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)

def save_npz(path: str | Path, **arrays):
    path = Path(path)
    ensure_dir(path.parent)
    np.savez(path, **arrays)

def load_npz(path: str | Path):
    return np.load(path, allow_pickle=False)
