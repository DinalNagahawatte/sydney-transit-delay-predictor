from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "delay_features.parquet"
ARTIFACTS_DIR = BASE_DIR / "models" / "artifacts"
REG_MODEL_PATH = ARTIFACTS_DIR / "delay_regressor.joblib"
CLF_MODEL_PATH = ARTIFACTS_DIR / "delay_classifier.joblib"

TARGET_REG = "target_delay"
TARGET_CLF = "is_delayed_3m"
CANDIDATE_FEATURES = [
    "hour",
    "day_of_week",
    "is_weekend",
    "is_peak",
    "stop_sequence",
    "departure_delay",
    "rolling_stop_delay_mean",
]


def train_and_evaluate() -> None:
    if not DATA_PATH.exists():
        print(f"No feature file at {DATA_PATH}; skipping baseline training.")
        return

    raw_df = pd.read_parquet(DATA_PATH)
    if raw_df.empty:
        print("delay_features.parquet is empty; skipping baseline training.")
        return

    reg_col = TARGET_REG if TARGET_REG in raw_df.columns else "arrival_delay"
    if reg_col not in raw_df.columns:
        print("Missing regression target column; skipping baseline training.")
        return

    feature_cols = [c for c in CANDIDATE_FEATURES if c in raw_df.columns]
    if not feature_cols:
        print("No feature columns found in delay_features.parquet; skipping.")
        return

    required_cols = list(dict.fromkeys(feature_cols + [reg_col]))
    df = raw_df.dropna(subset=required_cols).copy()
    if len(df) < 10:
        print(f"Only {len(df)} valid rows after dropna; skipping training.")
        return

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y_reg = pd.to_numeric(df[reg_col], errors="coerce").fillna(0.0)

    if TARGET_CLF in df.columns:
        y_clf = pd.to_numeric(df[TARGET_CLF], errors="coerce").fillna(0).astype(int)
    else:
        y_clf = (y_reg > 180).astype(int)

    if len(df) >= 25:
        X_train, _, y_reg_train, _, y_clf_train, _ = train_test_split(
            X, y_reg, y_clf, test_size=0.2, random_state=42
        )
    else:
        X_train, y_reg_train, y_clf_train = X, y_reg, y_clf

    reg_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )
    reg_model.fit(X_train, y_reg_train)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(reg_model, REG_MODEL_PATH)
    print(f"Saved regressor to {REG_MODEL_PATH}")

    if y_clf_train.nunique() >= 2:
        clf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            random_state=42,
            n_jobs=-1,
        )
        clf_model.fit(X_train, y_clf_train)
        joblib.dump(clf_model, CLF_MODEL_PATH)
        print(f"Saved classifier to {CLF_MODEL_PATH}")
    else:
        print("Classifier target has one class in this window; keeping existing artifact.")

    print("Saved trained baseline models to models/artifacts/")


if __name__ == "__main__":
    train_and_evaluate()