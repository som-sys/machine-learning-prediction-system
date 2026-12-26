import numpy as np
import pandas as pd

from model import explain, predict_risk, prepare, train


def test_any_columns():
    rng = np.random.default_rng(0)
    months = rng.integers(1, 60, 400)
    frame = pd.DataFrame({"user_id": [f"u{i}" for i in range(400)],
                          "months_active": months,
                          "plan_type": rng.choice(["basic", "pro"], 400),
                          "gone": np.where(months + rng.normal(0, 8, 400) < 20, "Y", "N")})
    X, y = prepare(frame, "gone", "Y")
    assert "user_id" not in X.columns
    model, average, metrics = train(X, y)
    assert metrics["roc_auc"] > 0.8
    customer = X.iloc[0].to_dict()
    base = model[-1].intercept_[0] + model[-1].coef_[0] @ average
    log_odds = base + explain(model, average, customer).sum()
    assert np.isclose(1 / (1 + np.exp(-log_odds)), predict_risk(model, customer))
