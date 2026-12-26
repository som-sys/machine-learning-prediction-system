"""The churn model. It learns from past rows who left and who stayed."""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from preprocessing import clean_columns, make_pipeline_for


def prepare(data, target, left_value, ignore=()):
    data = data.dropna(subset=[target])
    if data[target].nunique() != 2:
        raise ValueError("The churn column needs exactly two values, like Yes and No.")

    left = (data[target] == left_value).astype(int)
    if left.value_counts().min() < 10:
        raise ValueError("I need at least 10 rows that left and 10 that stayed.")

    features = clean_columns(data.drop(columns=[target, *ignore]))
    return features, left


def train(features, left):
    # Keep 20% aside so the scores come from rows the model has never seen.
    x_train, x_test, y_train, y_test = train_test_split(
        features, left, test_size=0.2, stratify=left, random_state=42)

    model = make_pipeline_for(features, LogisticRegression(max_iter=2000))
    model.fit(x_train, y_train)

    risk = model.predict_proba(x_test)[:, 1]
    flagged = risk >= 0.5
    scores = {
        "auc": roc_auc_score(y_test, risk),
        "precision": precision_score(y_test, flagged, zero_division=0),
        "recall": recall_score(y_test, flagged),
        "churn_rate": left.mean(),
    }
    average_row = model[0].transform(x_train).mean(axis=0)
    return model, average_row, scores


def risk_for(model, row):
    return float(model.predict_proba(pd.DataFrame([row]))[0, 1])


def reasons(model, average_row, row):
    """How much each detail pushes this row above or below an average one."""
    columns = model[0]
    values = columns.transform(pd.DataFrame([row]))[0]
    effects = model[-1].coef_[0] * (values - average_row)

    totals = {}
    for name, _, (column,) in columns.transformers_:
        if name != "remainder":
            totals[column] = effects[columns.output_indices_[name]].sum()
    return pd.Series(totals).sort_values(key=abs, ascending=False)
