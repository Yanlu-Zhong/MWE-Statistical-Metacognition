from __future__ import annotations
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def build_preprocessor(df: pd.DataFrame):
    categorical = [c for c in ["speaker_group", "rating_type", "corpus_tertile"] if c in df.columns]
    numeric = [c for c in ["corpus_z", "frequency_coca", "dispersion_coca", "forward_coca", "backward_coca", "length1", "length2", "t_score"] if c in df.columns]
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])

def evaluate_models(df: pd.DataFrame, target: str = "rating_z_by_participant") -> pd.DataFrame:
    data = df.dropna(subset=[target]).copy()
    X = data.drop(columns=[target])
    y = data[target]
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(n_estimators=80, random_state=42, min_samples_leaf=5, n_jobs=-1),
    }
    rows = []
    for name, model in models.items():
        pipe = Pipeline([("prep", build_preprocessor(data)), ("model", model)])
        scores = cross_validate(pipe, X, y, cv=cv, scoring={"r2":"r2", "neg_mae":"neg_mean_absolute_error"})
        rows.append({"model": name, "cv_r2_mean": scores["test_r2"].mean(), "cv_r2_sd": scores["test_r2"].std(), "cv_mae_mean": -scores["test_neg_mae"].mean()})
    return pd.DataFrame(rows)
