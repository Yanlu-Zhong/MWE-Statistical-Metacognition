from pathlib import Path
import pandas as pd
from mwe_metacognition_ml.modeling import evaluate_models
ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/processed/ml_feature_matrix.csv")
# sample for fast default runtime; remove .sample(...) for full run
df_small = df.sample(n=min(25000, len(df)), random_state=42)
res = evaluate_models(df_small)
res.to_csv(ROOT / "results/tables/ml_baseline_results.csv", index=False)
print(res.to_string(index=False))
