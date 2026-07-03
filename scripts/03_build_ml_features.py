from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/processed/ml_feature_matrix.csv")
# A compact modeling view for quick ML experiments
cols = [c for c in ["speaker_group","rating_type","corpus_tertile","corpus_z","frequency_coca","dispersion_coca","forward_coca","backward_coca","length1","length2","t_score","rating_z_by_participant"] if c in df.columns]
compact = df[cols].dropna(subset=["rating_z_by_participant"]).copy()
compact.to_csv(ROOT / "data/processed/ml_compact_modeling_view.csv", index=False)
print(f"Wrote {len(compact):,} rows to data/processed/ml_compact_modeling_view.csv")
