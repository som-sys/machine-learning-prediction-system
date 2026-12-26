"""Train on any CSV and predict new rows."""
import tempfile
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.train import train


def render():
    st.header("Predict from your own data")
    data = st.file_uploader("Training CSV (past rows with known outcomes)", type="csv")
    if not data:
        return
    frame = pd.read_csv(data)
    target = st.selectbox("Column to predict", frame.columns, index=len(frame.columns) - 1)
    if st.button("Train model"):
        try:
            with tempfile.TemporaryDirectory() as folder, st.spinner("Training..."):
                data.seek(0)
                path = Path(folder) / "model.joblib"
                train(data, target, path)
                st.session_state.trained = (data.file_id, target, joblib.load(path))
        except ValueError as error:
            st.error(f"Could not train on this file: {error}")
    trained = st.session_state.get("trained")
    if not trained or trained[:2] != (data.file_id, target):
        return
    pipeline, info = trained[2]["pipeline"], trained[2]["info"]
    st.write(f"Best model: **{info['model'].replace('_', ' ')}** ({info['task']})")
    st.write("Scores on rows it did not train on:",
             {k: round(float(v), 3) for k, v in info["test_metrics"].items()})

    new = st.file_uploader("New rows to predict (same columns)", type="csv")
    if not new:
        return
    rows = pd.read_csv(new)
    missing = [c for c in info["features"] if c not in rows.columns]
    if missing:
        st.error(f"Add these columns and upload again: {', '.join(missing)}")
        return
    try:
        rows["prediction"] = pipeline.predict(rows[info["features"]])
    except ValueError as error:
        st.error(f"Could not predict these rows: {error}")
        return
    st.dataframe(rows)
    st.download_button("Download predictions", rows.to_csv(index=False), "predictions.csv")
