from __future__ import annotations
import pandas as pd

def group_metric_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby(["speaker_group", "rating_type"])
              .agg(n=("rating", "size"),
                   mean_rating=("rating", "mean"),
                   mean_abs_difference=("speaker_corpus_abs_difference", "mean"))
              .reset_index())

def correlation_by_group_metric(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (group, typ), sub in df.dropna(subset=["rating_z_by_participant", "corpus_z"]).groupby(["speaker_group", "rating_type"]):
        rows.append({"speaker_group": group, "rating_type": typ, "correlation": sub["rating_z_by_participant"].corr(sub["corpus_z"]), "n": len(sub)})
    return pd.DataFrame(rows)
