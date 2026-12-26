"""Run: streamlit run app.py"""
import streamlit as st

import churn_tab
import csv_tab

st.set_page_config(page_title="Prediction Studio", page_icon="🔮", layout="wide")
st.markdown("""
<style>
.stApp {background: radial-gradient(circle at 10% 0%, #312e81 0%, #0b1020 45%),
        #0b1020;}
.block-container {max-width: 1050px;}
.hero {background: linear-gradient(120deg, #06b6d4, #6366f1, #ec4899);
       padding: 3rem 2rem; border-radius: 24px; text-align: center;
       box-shadow: 0 12px 40px rgba(99,102,241,.45); margin-bottom: 1.5rem;}
.hero h1 {color: white; font-size: 3rem; margin: 0; padding: 0;}
.hero p {color: white; font-size: 1.15rem; margin: .5rem 0 0;}
.stTabs [role="tablist"] {gap: 10px; justify-content: center;}
.stTabs [role="tab"] {background: #171f38; padding: 0 22px; border-radius: 999px;}
.stTabs [role="tab"][aria-selected="true"] {
       background: linear-gradient(90deg, #6366f1, #ec4899); color: white;}
[data-testid="stFileUploaderDropzone"] {border: 2px dashed #a78bfa; padding: 1.5rem;}
[data-testid="stMetric"] {background: #171f38; padding: 1rem; border-radius: 16px;
       border-left: 5px solid #22d3ee;}
.stTabs [role="tablist"]::after, .react-aria-SelectionIndicator {display: none !important;}
</style>
<div class="hero">
  <h1>🔮 Prediction Studio</h1>
  <p>Spot the customers and products at risk before you lose them.</p>
</div>
""", unsafe_allow_html=True)

churn, product, custom = st.tabs(["👥 Customer churn", "📦 Product churn", "📂 Your own CSV"])
with churn:
    churn_tab.render()
with product:
    churn_tab.render("product", "be dropped", "were dropped")
with custom:
    csv_tab.render()
