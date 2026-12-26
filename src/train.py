"""Train, compare and save the best model for a CSV (or the sample dataset)."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_PATH = Path("models/model.joblib")


def load_data(csv=None, target=None):
    if csv is None:
        frame = load_breast_cancer(as_frame=True).frame
        return frame.drop(columns="target"), frame["target"]
    if target is None:
        raise ValueError("--target is required with --data")
    frame = pd.read_csv(csv)
    if target not in frame.columns:
        raise ValueError(f"Column '{target}' not found. Columns: {list(frame.columns)}")
    frame = frame.dropna(subset=[target])
    return frame.drop(columns=target), frame[target]


def detect_task(y):
    is_number = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
    return "regression" if is_number and y.nunique() > 20 else "classification"


def build_pipeline(X, model):
    numeric = X.select_dtypes(include="number").columns.tolist()
    other = [c for c in X.columns if c not in numeric]
    prep = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), other),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def train(csv=None, target=None, out=MODEL_PATH):
    X, y = load_data(csv, target)
    task = detect_task(y)
    classify = task == "classification"
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if classify else None)

    if classify:
        models = {"logistic_regression": LogisticRegression(max_iter=2000),
                  "random_forest": RandomForestClassifier(random_state=42)}
        scoring = "f1_weighted"
    else:
        models = {"ridge": Ridge(),
                  "random_forest": RandomForestRegressor(random_state=42)}
        scoring = "r2"

    # Choose using training data only, so the test score stays honest.
    scores = {name: cross_val_score(build_pipeline(X, m), X_train, y_train,
                                    cv=5, scoring=scoring).mean()
              for name, m in models.items()}
    best = max(scores, key=scores.get)
    pipeline = build_pipeline(X, models[best]).fit(X_train, y_train)
    pred = pipeline.predict(X_test)

    if classify:
        metrics = {"accuracy": accuracy_score(y_test, pred),
                   "f1_weighted": f1_score(y_test, pred, average="weighted")}
    else:
        metrics = {"r2": r2_score(y_test, pred),
                   "mae": mean_absolute_error(y_test, pred)}

    info = {"task": task, "model": best, "features": list(X.columns),
            "numeric": X.select_dtypes(include="number").columns.tolist(),
            "cv_scores": scores, "test_metrics": metrics}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "info": info}, out)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="CSV file (omit to use the sample dataset)")
    parser.add_argument("--target", help="column to predict")
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.target), indent=2))
