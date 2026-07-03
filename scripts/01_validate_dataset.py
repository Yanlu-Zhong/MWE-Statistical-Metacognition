from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
features = pd.read_csv(ROOT / "data/processed/binomial_features.csv")
ratings = pd.read_csv(ROOT / "data/processed/rating_data_long_anonymized.csv")
ml = pd.read_csv(ROOT / "data/processed/ml_feature_matrix.csv")
assert features["item_id"].nunique() == 300
assert set(["frequency","dispersion","forward","backward"]).issubset(set(ratings["rating_type"].unique()))
assert "ID" not in ratings.columns
assert ml.shape[0] > 100000
print("Dataset validation passed.")
print(f"Items: {features['item_id'].nunique()}")
print(f"Rating rows: {len(ratings):,}")
print(f"ML rows: {len(ml):,}")
