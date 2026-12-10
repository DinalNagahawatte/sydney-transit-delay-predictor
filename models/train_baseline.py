import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = "data/processed/delay_features.parquet"
MODEL_DIR = "models/artifacts"


def train_and_evaluate():
    df = pd.read_parquet(DATA_PATH).dropna(
        subset=["route_short_name", "direction_id", "stop_sequence", "hour", "day_of_week", "target_delay"]
    ).copy()

    print("=== Top 5 Most Delayed Stops (Mean Delay in Seconds) ===")
    top_stops = (
        df.groupby(["route_short_name", "stop_name"])["target_delay"]
        .agg(["count", "mean"])
        .query("count >= 3")
        .sort_values("mean", ascending=False)
        .head(5)
        .round(1)
    )
    print(top_stops, "\n")

    cat_cols = ["route_short_name", "direction_id"]
    num_cols = ["stop_sequence", "hour", "day_of_week", "is_weekend", "is_peak", "stop_lat", "stop_lon"]
    df = df.dropna(subset=num_cols).copy()

    X = df[cat_cols + num_cols]
    y_reg = df["target_delay"]
    y_cls = df["is_delayed_3min"]

    X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test = train_test_split(
        X, y_reg, y_cls, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    reg_pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", RandomForestRegressor(n_estimators=150, random_state=42)),
        ]
    )
    reg_pipeline.fit(X_train, y_reg_train)
    reg_preds = reg_pipeline.predict(X_test)

    print("=== Delay Regression Benchmark ===")
    print(f"MAE: {mean_absolute_error(y_reg_test, reg_preds):.2f} seconds")
    print(f"R2:  {r2_score(y_reg_test, reg_preds):.3f}\n")

    cls_pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced")),
        ]
    )
    cls_pipeline.fit(X_train, y_cls_train)
    cls_preds = cls_pipeline.predict(X_test)

    print("=== >3 Min Delay Classification Benchmark ===")
    print(classification_report(y_cls_test, cls_preds, zero_division=0))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(reg_pipeline, os.path.join(MODEL_DIR, "delay_regressor.joblib"))
    joblib.dump(cls_pipeline, os.path.join(MODEL_DIR, "delay_classifier.joblib"))
    print(f"Saved trained baseline models to {MODEL_DIR}/")


if __name__ == "__main__":
    train_and_evaluate()