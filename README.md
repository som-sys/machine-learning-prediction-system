# ML Prediction System: churn and house prices

Which customers might leave, which products might be discontinued, and how much might a property sell for? This Streamlit project explores those questions with small supervised-learning models and comparison metrics.

**Live demo:** [Open the Streamlit application](https://machine-learning-prediction-system-jwrrt7ycufeon3m9fsbwnh.streamlit.app/)

## Business questions

Customer and product churn can point to records that deserve closer review. The general prediction workflow addresses a different problem: estimate an unknown column from historical records, for example property prices. The app is a learning tool, not a production risk or pricing system.

## Try the app

### Churn

Choose **Customer** or **Product**, select a built-in sample or upload a CSV. Identify the target column and the value meaning a customer or product was lost. Exclude IDs and fields available only after the event. Enter a new record to estimate risk, inspect feature contributions and compare what-if changes.

![Customer churn demo with risk estimate and feature contributions](assets/screenshots/customer-churn.png)

![Product risk demo using the original product sample](assets/screenshots/product-risk.png)

### Predict a column

Switch to **Predict anything**, select the included house price history, choose `price_lakhs` and click **Train**. The app compares two candidate models via cross-validation. Use the new-houses sample or upload matching feature columns, then download the predictions.

![House price estimates generated from the built-in sample](assets/screenshots/house-price-predictions.png)

Screenshots were captured from the running local application. None represents a deployed or mock dashboard.

## Sample data

These CSVs are synthetic. They are available in the corresponding app controls and as downloads.

| Dataset | Rows | Use |
|---|---:|---|
| [customers.csv](sample_data/customers.csv) | 600 | Original customer churn |
| [customers_subscription.csv](sample_data/customers_subscription.csv) | 240 | Additional subscription churn scenario |
| [products.csv](sample_data/products.csv) | 600 | Original discontinued products |
| [products_seasonal.csv](sample_data/products_seasonal.csv) | 260 | Additional seasonal product scenario |
| [houses_train.csv](sample_data/houses_train.csv) | 590 | Historical house prices; target is price_lakhs |
| [houses_new.csv](sample_data/houses_new.csv) | 10 | New rows without a price to predict |

## Analytical approach

The original workflow removes rows with missing targets, excludes ID columns where appropriate and cleans unusable feature columns. The scikit-learn pipelines impute missing values, standardize numeric features and one-hot encode categories. Preprocessing is fitted within the training pipeline.

The churn tab trains logistic regression and evaluates precision, recall and ROC AUC on a stratified holdout. The generic prediction workflow uses a simple target-type heuristic and cross-validation to compare Ridge or logistic regression with a random forest, then refits the winner on the labelled data. A numeric target with more than 20 distinct values is treated as regression.

## What the model comparison found

The original fixed-seed, 20% holdout experiment was rerun using `evaluate.py`.

| Model | Churn ROC AUC (higher is better) | House price MAE in lakhs (lower is better) |
|---|---:|---:|
| Logistic regression / Ridge | 0.916 | 4.45 |
| Random forest | 0.896 | 5.64 |

Logistic regression identified 51 of 64 customers who left, while the random forest identified 50. The simpler models performed better on these synthetic splits; that is not evidence that they will always perform better on real data. The separate UCI Wine benchmark in [GUIDE.md](GUIDE.md) tests the preprocessing workflow on real measurements and is not a churn validation.

## Run locally

Tested with Python 3.12.

```bash
git clone https://github.com/som-sys/machine-learning-prediction-system.git
cd machine-learning-prediction-system
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To reproduce the examples and check the code:

```bash
python evaluate.py
python wine_benchmark.py
python -m pytest -q
```

## Project structure

| Path | Purpose |
|---|---|
| `app.py`, `churn_page.py`, `csv_page.py` | Original Streamlit interface and workflows |
| `churn.py`, `preprocessing.py` | Original training and preprocessing logic |
| `evaluate.py`, `wine_benchmark.py` | Model comparison scripts |
| `demo_data.py`, `sample_data/` | Demo loading controls and sample CSV files |
| `history.py`, `style.css` | Session history and appearance |
| `tests/` | Input, model and application tests |
| `assets/screenshots/` | Actual local app screenshots |

## Tools and limitations

Python, pandas, NumPy, scikit-learn and Streamlit.

This project uses small illustrative datasets and a simple task-selection heuristic. For churn, at least ten rows per class are required. The generic prediction score is a cross-validation score, not a final independent test score. Model contributions and what-if comparisons are associations, not causal effects. Before deploying a real business model I would check leakage, collect later validation data, evaluate threshold costs and monitor drift.

[Detailed guide](GUIDE.md) · [Source change notes](PORTFOLIO_CHANGES.md)
