# Machine Learning Prediction System

- **Customer churn:** upload past customer data, then see one customer's estimated churn risk,
  what drives it and what changes if a detail changes. Uses logistic regression.
- **Your own CSV:** compares two models (logistic or ridge regression against random forest)
  and predicts new rows.

## Run
    python -m pip install -r requirements.txt
    python -m streamlit run app.py
    python -m pytest

## Limits
- The churn column needs two values, with at least 10 customers of each.
- Remove IDs and anything only known after a customer left, or the results will look falsely good.
- What-if results are associations, not proof that a change would keep a customer.
- Accuracy depends on your data; check it in the app.
