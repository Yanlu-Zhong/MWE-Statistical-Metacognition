from pathlib import Path
import pandas as pd
from mwe_metacognition_ml.metrics import group_metric_summary, correlation_by_group_metric
ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/processed/ml_feature_matrix.csv")
summary = group_metric_summary(df)
summary.to_csv(ROOT / "results/tables/group_metric_summary_recomputed.csv", index=False)
corr = correlation_by_group_metric(df)
corr.to_csv(ROOT / "results/tables/correlation_by_group_metric.csv", index=False)
print(summary.head().to_string(index=False))
