from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]

def test_core_files_exist():
    assert (ROOT / "data/processed/binomial_features.csv").exists()
    assert (ROOT / "data/processed/rating_data_long_anonymized.csv").exists()
    assert (ROOT / "data/processed/ml_feature_matrix.csv").exists()

def test_no_source_participant_id_column_in_ratings():
    df = pd.read_csv(ROOT / "data/processed/rating_data_long_anonymized.csv", nrows=5)
    assert "ID" not in df.columns
    assert "participant_id" in df.columns

def test_expected_dimensions():
    features = pd.read_csv(ROOT / "data/processed/binomial_features.csv")
    ratings = pd.read_csv(ROOT / "data/processed/rating_data_long_anonymized.csv")
    assert features["item_id"].nunique() == 300
    assert set(ratings["rating_type"].unique()) == {"frequency", "dispersion", "forward", "backward"}
