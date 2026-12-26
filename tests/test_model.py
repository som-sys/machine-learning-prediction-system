import numpy as np
import pandas as pd

import churn


def test_learns_an_obvious_pattern():
    random = np.random.default_rng(0)
    months = random.integers(1, 60, 400)
    data = pd.DataFrame({
        "months": months,
        "plan": random.choice(["basic", "pro"], 400),
        "gone": np.where(months + random.normal(0, 8, 400) < 20, "Y", "N"),
    })
    features, left = churn.prepare(data, "gone", "Y")
    model, _, scores = churn.train(features, left)

    assert scores["auc"] > 0.8
    new_person = {"months": 2, "plan": "basic"}
    old_timer = {"months": 55, "plan": "basic"}
    assert churn.risk_for(model, new_person) > churn.risk_for(model, old_timer)


import pytest
from csv_page import best_model


def test_prepare_rejects_rare_churn_class():
    data = pd.DataFrame({"usage": range(20), "gone": ["Y"] + ["N"] * 19})
    with pytest.raises(ValueError, match="at least 10"):
        churn.prepare(data, "gone", "Y")


def test_prepare_rejects_no_useful_features():
    data = pd.DataFrame({"constant_feature": [1] * 20, "gone": ["Y", "N"] * 10})
    with pytest.raises(ValueError, match="no useful columns"):
        churn.prepare(data, "gone", "Y")


def test_best_model_handles_small_binary_dataset():
    data = pd.DataFrame({
        "usage": list(range(12)),
        "plan": ["basic", "pro"] * 6,
        "gone": ["Y", "N", "N", "Y"] * 3,
    })
    model, columns, name, score = best_model(data, "gone")
    assert set(columns) == {"usage", "plan"}
    assert name in {"Logistic regression", "Random forest"}
    assert 0 <= score <= 1
    assert len(model.predict(data[columns])) == len(data)


def test_best_model_reports_missing_target_rows():
    data = pd.DataFrame({"usage": [1, 2, 3, 4], "target": [1, 2, None, 4]})
    with pytest.raises(ValueError, match="at least five"):
        best_model(data, "target")


def test_best_model_rejects_singleton_class():
    data = pd.DataFrame({
        "usage": range(10),
        "target": ["rare"] + ["common"] * 9,
    })
    with pytest.raises(ValueError, match="at least two rows"):
        best_model(data, "target")
