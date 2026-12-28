"""Upload-compatible built-in examples for the existing prediction pages."""
from io import BytesIO
from pathlib import Path

import streamlit as st

DATA = Path(__file__).resolve().parent / "sample_data"
CHURN_SAMPLES = {
    "customer": {"Original customer data": "customers.csv",
                 "Subscription scenario": "customers_subscription.csv"},
    "product": {"Original product data": "products.csv",
                "Seasonal product scenario": "products_seasonal.csv"},
}


def choose_file(label, key, examples):
    """Return an uploaded file or a read-only-in-practice sample file in memory."""
    if not examples:
        return st.file_uploader(label, type="csv", key=key)
    option = st.selectbox("Data source", [*examples, "Upload your own CSV"], key=f"{key}_source")
    if option == "Upload your own CSV":
        return st.file_uploader(label, type="csv", key=key)
    path = DATA / examples[option]
    content = path.read_bytes()
    st.download_button("Download sample CSV", content, path.name, mime="text/csv", key=f"{key}_download")
    file = BytesIO(content)
    file.name = path.name
    file.file_id = f"sample:{path.name}"
    return file
