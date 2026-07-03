from __future__ import annotations
import pandas as pd

def zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    sd = values.std(ddof=0)
    if not sd or pd.isna(sd):
        return values * 0
    return (values - values.mean()) / sd

def add_speaker_corpus_difference(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["speaker_corpus_abs_difference"] = (out["rating_z_by_participant"] - out["corpus_z"]).abs()
    return out

def make_tertiles(series: pd.Series) -> pd.Series:
    return pd.qcut(series.rank(method="first"), 3, labels=["low", "medium", "high"])
