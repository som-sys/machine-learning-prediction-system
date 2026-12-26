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
