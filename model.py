"""Churn model for any CSV: preparation, training and explanations."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def prepare(frame, target, left_value, ignore=()):
    frame = frame.dropna(subset=[target])
    if frame[target].nunique() != 2:
        raise ValueError("The churn column must have exactly two values, such as Yes and No.")
    y = (frame[target] == left_value).astype(int)
    if y.value_counts().min() < 10:
        raise ValueError("Need at least 10 customers who left and 10 who stayed.")
    X = frame.drop(columns=[target, *ignore]).copy()
    for column in list(X.columns):
        if not pd.api.types.is_numeric_dtype(X[column]):
            text = X[column].astype("string").str.strip().replace("", pd.NA)
            numbers = pd.to_numeric(text, errors="coerce")
            if text.notna().any() and numbers.notna().sum() >= 0.95 * text.notna().sum():
                X[column] = numbers.astype(float)
            elif text.nunique() > 50:  # IDs, names and free text
                X = X.drop(columns=column)
                continue
            else:
                X[column] = text.astype(object).where(text.notna(), np.nan)
        if X[column].nunique() < 2:
            X = X.drop(columns=column)
    if X.empty or not len(X.columns):
        raise ValueError("No usable columns are left to learn from.")
    return X, y


def train(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    steps = []
    for i, column in enumerate(X.columns):
        if pd.api.types.is_numeric_dtype(X[column]):
            step = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        else:
            step = make_pipeline(SimpleImputer(strategy="most_frequent"),
                                 OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        steps.append((f"f{i}", step, [column]))
    model = make_pipeline(ColumnTransformer(steps), LogisticRegression(max_iter=2000))
    model.fit(X_train, y_train)
    risk = model.predict_proba(X_test)[:, 1]
    flagged = risk >= 0.5
    metrics = {"roc_auc": roc_auc_score(y_test, risk),
               "precision": precision_score(y_test, flagged, zero_division=0),
               "recall": recall_score(y_test, flagged),
               "churn_rate": float(y.mean())}
    average = model[0].transform(X_train).mean(axis=0)
    return model, average, metrics


def predict_risk(model, customer):
    return float(model.predict_proba(pd.DataFrame([customer]))[0, 1])


def explain(model, average, customer):
    """How far each detail moves this customer's log-odds from the average."""
    prep = model[0]
    row = prep.transform(pd.DataFrame([customer]))[0]
    parts = model[-1].coef_[0] * (row - average)
    totals = {column: float(parts[prep.output_indices_[name]].sum())
              for name, _, (column,) in prep.transformers_ if name != "remainder"}
    return pd.Series(totals).sort_values(key=abs, ascending=False)
