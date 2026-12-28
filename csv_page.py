"""Predict any column from a CSV using a small model comparison."""
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score

from demo_data import choose_file
from preprocessing import clean_columns, make_pipeline_for


def best_model(data, target):
    """Compare two simple models using cross-validation, then fit the winner."""
    if target not in data.columns:
        raise ValueError("Choose a target column that exists in the uploaded data.")

    data = data.dropna(subset=[target]).copy()
    if len(data) < 5:
        raise ValueError("I need at least five rows with a known target value.")

    answers = data[target]
    ids = [name for name in data.columns
           if name != target and name.lower().endswith("id")]
    features = clean_columns(data.drop(columns=[target, *ids]))
    if features.empty:
        raise ValueError("There are no useful feature columns left after cleaning.")

    is_regression = (pd.api.types.is_numeric_dtype(answers)
                     and answers.nunique() > 20)
    if is_regression:
        options = {"Ridge regression": Ridge(),
                   "Random forest": RandomForestRegressor(random_state=42)}
        folds = min(5, len(data))
    else:
        smallest_class = int(answers.value_counts().min())
        if smallest_class < 2:
            raise ValueError(
                "Each target category needs at least two rows for cross-validation."
            )
        folds = min(5, smallest_class)
        options = {
            "Logistic regression": LogisticRegression(max_iter=2000),
            "Random forest": RandomForestClassifier(random_state=42),
        }

    scores = {}
    for name, algorithm in options.items():
        pipeline = make_pipeline_for(features, algorithm)
        try:
            scores[name] = float(cross_val_score(
                pipeline, features, answers, cv=folds, error_score="raise"
            ).mean())
        except (ValueError, TypeError) as problem:
            raise ValueError(f"Could not evaluate {name.lower()}: {problem}") from problem

    name = max(scores, key=scores.get)
    model = make_pipeline_for(features, options[name]).fit(features, answers)
    return model, list(features.columns), name, scores[name]


def show():
    file = choose_file("Upload past data with known answers (CSV)", "training_file",
                       {"House price history": "houses_train.csv"})
    if not file:
        return
    try:
        file.seek(0)
        data = pd.read_csv(file)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as problem:
        st.error(f"Could not read this CSV: {problem}")
        return
    if data.empty or len(data.columns) < 2:
        st.error("The CSV needs at least one feature column and one target column.")
        return

    target = st.selectbox("What do you want to predict?", data.columns,
                          index=len(data.columns) - 1)
    if st.button("Train"):
        try:
            with st.spinner("Learning from your data..."):
                st.session_state.trained = (file.file_id, target, best_model(data, target))
        except (ValueError, TypeError) as problem:
            st.error(f"That didn't work: {problem}")

    trained = st.session_state.get("trained")
    if not trained or trained[:2] != (file.file_id, target):
        return
    model, columns, name, score = trained[2]
    st.success(
        f"{name} did best, with a {score:.2f} mean cross-validation score "
        "(1.00 is perfect on these validation folds)."
    )
    st.caption("This is a cross-validation score, not a separate final test-set result.")

    examples = {"New houses": "houses_new.csv"} if file.file_id == "sample:houses_train.csv" else {}
    new_file = choose_file("Now upload the rows you want predicted", "prediction_file", examples)
    if not new_file:
        return
    try:
        new_file.seek(0)
        rows = pd.read_csv(new_file)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as problem:
        st.error(f"Could not read these rows: {problem}")
        return

    missing = [column for column in columns if column not in rows.columns]
    if missing:
        st.error("These columns are missing: " + ", ".join(missing))
        return
    try:
        rows["prediction"] = model.predict(rows[columns])
    except (ValueError, TypeError) as problem:
        st.error(f"Could not predict these rows: {problem}")
        return
    st.dataframe(rows, use_container_width=True)
    st.download_button("Download results", rows.to_csv(index=False),
                       "predictions.csv", mime="text/csv")
