"""Cleaning steps shared by both pages."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def clean_columns(table):
    table = table.copy()
    for name in list(table.columns):
        if not pd.api.types.is_numeric_dtype(table[name]):
            text = table[name].astype("string").str.strip().replace("", pd.NA)
            numbers = pd.to_numeric(text, errors="coerce")
            if text.notna().any() and numbers.notna().sum() >= 0.95 * text.notna().sum():
                table[name] = numbers.astype(float)  # numbers saved as text
            elif text.nunique() > 50:
                table = table.drop(columns=name)  # names, IDs, comments
                continue
            else:
                table[name] = text.astype(object).where(text.notna(), np.nan)
        if table[name].nunique() < 2:
            table = table.drop(columns=name)

    if table.shape[1] == 0:
        raise ValueError("There are no useful columns left to learn from.")
    return table


def make_pipeline_for(features, algorithm):
    steps = []
    for number, name in enumerate(features.columns):
        if pd.api.types.is_numeric_dtype(features[name]):
            step = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        else:
            step = make_pipeline(SimpleImputer(strategy="most_frequent"),
                                 OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        steps.append((f"column{number}", step, [name]))
    return make_pipeline(ColumnTransformer(steps), algorithm)
