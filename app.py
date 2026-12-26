"""Start the app with: python -m streamlit run app.py"""
from pathlib import Path

import streamlit as st

import churn_page
import csv_page
import history

st.set_page_config(page_title="ML Prediction System", layout="wide")

css = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
st.markdown(
    '<div class="banner"><h1>ML Prediction System</h1>'
    "<p>Upload your past data and check the risk for a customer or a product.</p></div>",
    unsafe_allow_html=True,
)

churn_tab, csv_tab = st.tabs(["Churn", "Predict anything"])

with churn_tab:
    choice = st.radio("I want to check a", ["Customer", "Product"], horizontal=True)
    churn_page.show(choice.lower())

with csv_tab:
    csv_page.show()

history.show()
