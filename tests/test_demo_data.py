from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import churn
from demo_data import CHURN_SAMPLES, DATA
from csv_page import best_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("kind,filename", [
    (kind, filename)
    for kind, examples in CHURN_SAMPLES.items() for filename in examples.values()
])
def test_churn_examples(kind, filename):
    data = pd.read_csv(DATA / filename)
    target = "churn" if kind == "customer" else "discontinued"
    features, labels = churn.prepare(data, target, "Yes", [f"{kind}_id"])
    model, _, scores = churn.train(features, labels)
    assert 0 <= scores["auc"] <= 1
    assert 0 <= churn.risk_for(model, features.iloc[0].to_dict()) <= 1


def test_house_price_samples():
    train = pd.read_csv(DATA / "houses_train.csv")
    rows = pd.read_csv(DATA / "houses_new.csv")
    model, cols, name, score = best_model(train, "price_lakhs")
    assert name in {"Ridge regression", "Random forest"}
    assert len(model.predict(rows[cols])) == len(rows)


def test_streamlit_samples():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    for kind, samples in CHURN_SAMPLES.items():
        app.radio[0].set_value(kind.title()).run()
        for label in samples:
            app.selectbox(key=f"{kind}_file_source").select(label).run()
            assert not app.exception and not app.error
            assert any("Risk of losing this one:" in heading.value for heading in app.subheader)
    train = next(b for b in app.button if b.label == "Train")
    train.click().run(timeout=90)
    assert not app.exception and not app.error
    assert any("did best" in s.value for s in app.success)
    assert any("prediction" in d.value.columns for d in app.dataframe)
    assert len(app.get("download_button")) >= 3
