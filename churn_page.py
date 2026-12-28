"""What you see on the Churn tab."""
import pandas as pd
import streamlit as st

import churn
import history
from demo_data import CHURN_SAMPLES, choose_file

@st.cache_resource(show_spinner=False)
def cached_churn_model(features, left):
    """Reuse the fitted model during Streamlit reruns for the same uploaded data."""
    return churn.train(features, left)


LEFT_WORDS = ("yes", "1", "true", "churned", "left", "dropped", "discontinued")


def show(kind):
    """kind is either 'customer' or 'product'."""
    file = choose_file(f"Upload your {kind} data (CSV)", f"{kind}_file", CHURN_SAMPLES[kind])
    if not file:
        st.info("Add a file with past records, including which ones you lost.")
        return

    try:
        file.seek(0)
        data = pd.read_csv(file)
        features, left = pick_columns(data, kind)
        model, average_row, scores = cached_churn_model(features, left)
    except (ValueError, UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as problem:
        st.error(f"That didn't work: {problem}")
        return

    row = ask_details(features, f"{kind}_{file.file_id}")
    risk = churn.risk_for(model, row)
    history.add(kind, file.name, row, risk)

    show_risk(risk, scores["churn_rate"])
    show_reasons(model, average_row, row)
    show_what_if(model, features, row, risk, kind)

    with st.expander("How far can I trust this?"):
        st.write(f"On rows it had not seen, the model caught {scores['recall']:.0%} of the ones "
                 f"that were lost. When it flagged one, it was right {scores['precision']:.0%} "
                 f"of the time. ROC AUC: {scores['auc']:.2f}.")


def pick_columns(data, kind):
    names = list(data.columns)
    guess = next((i for i, n in enumerate(names) if "churn" in n.lower()), len(names) - 1)
    target = st.selectbox("Which column says who was lost?", names, index=guess,
                          key=f"{kind}_target")

    values = list(data[target].dropna().unique())
    if len(values) != 2:
        raise ValueError("Pick a column with exactly two values, like Yes and No.")
    likely = next((i for i, v in enumerate(values) if str(v).strip().lower() in LEFT_WORDS), 0)
    left_value = st.selectbox("Which value means lost?", values, index=likely, key=f"{kind}_value")

    others = [n for n in names if n != target]
    ids = [n for n in others if n.lower().endswith("id")]
    ignore = st.multiselect("Skip these columns (IDs, or anything only known afterwards)",
                            others, default=ids, key=f"{kind}_skip")
    return churn.prepare(data, target, left_value, ignore)


def ask_details(features, key):
    st.subheader("Fill in the details")
    row, boxes = {}, st.columns(2)
    for i, name in enumerate(features.columns):
        label = name.replace("_", " ")
        box = boxes[i % 2]
        if pd.api.types.is_numeric_dtype(features[name]):
            row[name] = box.number_input(label, value=float(features[name].median()),
                                         key=f"{key}_{name}")
        else:
            options = sorted(features[name].dropna().unique(), key=str)
            row[name] = box.selectbox(label, options, key=f"{key}_{name}")
    return row


def show_risk(risk, usual):
    st.subheader(f"Risk of losing this one: {risk:.0%}")
    st.progress(risk)
    st.caption(f"For comparison, {usual:.0%} of the rows in your file were lost.")


def show_reasons(model, average_row, row):
    st.subheader("Why?")
    for name, effect in churn.reasons(model, average_row, row).head(4).items():
        direction = "pushes the risk up" if effect > 0 else "pulls the risk down"
        st.write(f"**{name.replace('_', ' ')}** ({row[name]}) {direction}")


def show_what_if(model, features, row, risk, kind):
    choices = [n for n in features.columns if not pd.api.types.is_numeric_dtype(features[n])]
    if not choices:
        return
    st.subheader("What if something changed?")
    name = st.selectbox("Change this", choices, key=f"{kind}_whatif")
    for option in sorted(features[name].dropna().unique(), key=str):
        if option != row[name]:
            new_risk = churn.risk_for(model, {**row, name: option})
            st.write(f"{option}: {new_risk:.0%}")
    st.caption("These are patterns from past data, not a promise.")
