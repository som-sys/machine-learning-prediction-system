"""Predict any column from any CSV."""
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score

from preprocessing import clean_columns, make_pipeline_for


def best_model(data, target):
    data = data.dropna(subset=[target])
    answers = data[target]
    ids = [n for n in data.columns if n != target and n.lower().endswith("id")]
    features = clean_columns(data.drop(columns=[target, *ids]))

    # Many different numbers means we predict a value, otherwise a category.
    if pd.api.types.is_numeric_dtype(answers) and answers.nunique() > 20:
        options = {"Ridge regression": Ridge(), "Random forest": RandomForestRegressor()}
    else:
        options = {"Logistic regression": LogisticRegression(max_iter=2000),
                   "Random forest": RandomForestClassifier()}

    scores = {name: cross_val_score(make_pipeline_for(features, algorithm),
                                    features, answers, cv=5).mean()
              for name, algorithm in options.items()}
    name = max(scores, key=scores.get)
    model = make_pipeline_for(features, options[name]).fit(features, answers)
    return model, list(features.columns), name, scores[name]


def show():
    file = st.file_uploader("Upload past data with known answers (CSV)", type="csv")
    if not file:
        return
    file.seek(0)
    data = pd.read_csv(file)
    target = st.selectbox("What do you want to predict?", data.columns,
                          index=len(data.columns) - 1)

    if st.button("Train"):
        try:
            with st.spinner("Learning from your data..."):
                st.session_state.trained = (file.file_id, target, best_model(data, target))
        except ValueError as problem:
            st.error(f"That didn't work: {problem}")

    trained = st.session_state.get("trained")
    if not trained or trained[:2] != (file.file_id, target):
        return
    model, columns, name, score = trained[2]
    st.success(f"{name} did best, with a test score of {score:.2f} (1.00 is perfect).")

    new_file = st.file_uploader("Now upload the rows you want predicted", type="csv")
    if not new_file:
        return
    rows = pd.read_csv(new_file)
    missing = [n for n in columns if n not in rows.columns]
    if missing:
        st.error("These columns are missing: " + ", ".join(missing))
        return
    try:
        rows["prediction"] = model.predict(rows[columns])
    except ValueError as problem:
        st.error(f"Could not predict these rows: {problem}")
        return
    st.dataframe(rows)
    st.download_button("Download results", rows.to_csv(index=False), "predictions.csv")
