from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

def load_features(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path) if path else ROOT / "data" / "processed" / "binomial_features.csv"
    return pd.read_csv(path)

def load_ratings(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path) if path else ROOT / "data" / "processed" / "rating_data_long_anonymized.csv"
    return pd.read_csv(path)

def load_ml_matrix(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path) if path else ROOT / "data" / "processed" / "ml_feature_matrix.csv"
    return pd.read_csv(path)
