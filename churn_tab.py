"""The customer churn tab: trains only on the uploaded file."""
import pandas as pd
import streamlit as st

from model import explain, predict_risk, prepare, train


def render():
    st.header("Will this customer leave?")
    data = st.file_uploader("Customer CSV (past customers, including who left)",
                            type="csv", key="churn_file")
    if not data:
        st.info("Upload your customer data to begin.")
        return
    try:
        data.seek(0)
        frame = pd.read_csv(data)
    except (ValueError, UnicodeDecodeError) as error:
        st.error(f"Could not read this CSV: {error}")
        return

    names = list(frame.columns)
    guess = next((i for i, c in enumerate(names) if "churn" in c.lower()), len(names) - 1)
    target = st.selectbox("Column that shows who left", names, index=guess)
    values = list(frame[target].dropna().unique())
    if len(values) != 2:
        st.error("Pick a column with exactly two values, such as Yes and No.")
        return
    likely = next((i for i, v in enumerate(values)
                   if str(v).strip().lower() in ("yes", "1", "true", "churned", "left")), 0)
    left_value = st.selectbox("Value that means the customer left", values, index=likely)
    ids = [c for c in names if c != target and c.lower().endswith("id")]
    ignore = st.multiselect("Columns to ignore (IDs, or facts only known after leaving)",
                            [c for c in names if c != target], default=ids)

    try:
        X, y = prepare(frame, target, left_value, ignore)
        with st.spinner("Training the model..."):
            model, average, metrics = train(X, y)
    except ValueError as error:
        st.error(str(error))
        return

    st.subheader("Customer details")
    customer, columns = {}, st.columns(2)
    for i, name in enumerate(X.columns):
        box = columns[i % 2]
        key = f"{data.file_id}_{name}"
        if pd.api.types.is_numeric_dtype(X[name]):
            customer[name] = box.number_input(name, value=float(X[name].median()), key=key)
        else:
            options = sorted(X[name].dropna().unique(), key=str)
            customer[name] = box.selectbox(name, options, key=key)

    risk = predict_risk(model, customer)
    st.subheader(f"Estimated churn risk: {risk:.0%}")
    st.progress(risk)
    st.caption(f"Across all customers in your file, {metrics['churn_rate']:.0%} left.")

    st.subheader("What is driving this")
    for name, effect in explain(model, average, customer).head(4).items():
        direction = "raises" if effect > 0 else "lowers"
        st.write(f"**{name}** ({customer[name]}) {direction} the risk")

    choices = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if choices:
        st.subheader("What if one detail changed?")
        name = st.selectbox("Detail to change", choices)
        for option in sorted(X[name].dropna().unique(), key=str):
            if option != customer[name]:
                new = predict_risk(model, {**customer, name: option})
                st.write(f"{option}: {new:.0%} ({(new - risk) * 100:+.0f} points)")
        st.caption("An estimate from past patterns, not proof of cause.")

    with st.expander("How accurate is the model?"):
        st.write(f"On customers it did not train on: ROC AUC {metrics['roc_auc']:.2f}. "
                 f"At a 50% cut-off, {metrics['recall']:.0%} of leavers are caught and "
                 f"{metrics['precision']:.0%} of those flagged really left.")
"""The customer churn tab: trains only on the uploaded file."""
import pandas as pd
import streamlit as st

from model import explain, predict_risk, prepare, train


def render(item="customer", verb="leave", past="left"):
    st.header(f"Will this {item} {verb}?")
    data = st.file_uploader(f"{item.title()} CSV (past {item}s, including which {past})",
                            type="csv", key=f"{item}_file")
    if not data:
        st.info(f"Upload your {item} data to begin.")
        return
    try:
        data.seek(0)
        frame = pd.read_csv(data)
    except (ValueError, UnicodeDecodeError) as error:
        st.error(f"Could not read this CSV: {error}")
        return

    names = list(frame.columns)
    guess = next((i for i, c in enumerate(names) if "churn" in c.lower()), len(names) - 1)
    target = st.selectbox(f"Column that shows which {item}s {past}", names, index=guess,
                          key=f"{item}_target")
    values = list(frame[target].dropna().unique())
    if len(values) != 2:
        st.error("Pick a column with exactly two values, such as Yes and No.")
        return
    likely = next((i for i, v in enumerate(values)
                   if str(v).strip().lower() in ("yes", "1", "true", "churned", "left", "dropped", "discontinued")), 0)
    left_value = st.selectbox(f"Value that means the {item} " + ("left" if past == "left" else "was dropped"), values, index=likely,
                              key=f"{item}_value")
    ids = [c for c in names if c != target and c.lower().endswith("id")]
    ignore = st.multiselect("Columns to ignore (IDs, or facts only known after leaving)",
                            [c for c in names if c != target], default=ids,
                            key=f"{item}_ignore")

    try:
        X, y = prepare(frame, target, left_value, ignore)
        with st.spinner("Training the model..."):
            model, average, metrics = train(X, y)
    except ValueError as error:
        st.error(str(error))
        return

    with st.container(border=True):
        st.subheader(f"📝 {item.title()} details")
        customer, columns = {}, st.columns(2)
        for i, name in enumerate(X.columns):
            box = columns[i % 2]
            key = f"{item}_{data.file_id}_{name}"
            label = name.replace("_", " ")
            if pd.api.types.is_numeric_dtype(X[name]):
                customer[name] = box.number_input(label, value=float(X[name].median()), key=key)
            else:
                options = sorted(X[name].dropna().unique(), key=str)
                customer[name] = box.selectbox(label, options, key=key)

    risk = predict_risk(model, customer)
    level, show = (("High", st.error) if risk >= 0.6 else
                   ("Medium", st.warning) if risk >= 0.3 else ("Low", st.success))
    with st.container(border=True):
        first, second, third = st.columns(3)
        first.metric("Estimated churn risk", f"{risk:.0%}")
        second.metric(f"Average that {past}", f"{metrics['churn_rate']:.0%}")
        third.metric(f"{item.title()}s in file", f"{len(X):,}")
        st.progress(risk)
        show(f"{level} risk")

    with st.container(border=True):
        st.subheader("🔍 What is driving this")
        effects = explain(model, average, customer).head(5)
        chart = pd.DataFrame({"detail": [n.replace("_", " ") for n in effects.index],
                              "effect": effects.values})
        st.bar_chart(chart, x="detail", y="effect", horizontal=True, color="#6366f1")
        st.caption("Bars above zero raise the risk, bars below zero lower it.")

    choices = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if choices:
        with st.container(border=True):
            st.subheader("🔄 What if one detail changed?")
            name = st.selectbox("Detail to change", choices, key=f"{item}_whatif")
            others = [o for o in sorted(X[name].dropna().unique(), key=str) if o != customer[name]]
            columns = st.columns(3)
            for i, option in enumerate(others):
                new = predict_risk(model, {**customer, name: option})
                columns[i % 3].metric(str(option), f"{new:.0%}",
                                      f"{(new - risk) * 100:+.0f} points", delta_color="inverse")
            st.caption("An estimate from past patterns, not proof of cause.")

    with st.expander("How accurate is the model?"):
        st.write(f"On {item}s it did not train on: ROC AUC {metrics['roc_auc']:.2f}. "
                 f"At a 50% cut-off, {metrics['recall']:.0%} of those that {past} are caught and "
                 f"{metrics['precision']:.0%} of those flagged really {past}.")
