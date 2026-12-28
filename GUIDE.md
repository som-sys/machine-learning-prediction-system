# Predicting churn and house prices

### What happened on unseen rows?

![Model comparison](results.png)

Run `python evaluate.py` to repeat the experiment on the included synthetic files. I held out 20% with seed 42, stratifying churn. This separate example uses the app's preprocessing pipeline.

| Model | Churn ROC AUC ↑ | House price MAE in lakhs ↓ |
|---|---:|---:|
| Logistic regression / Ridge | 0.916 | 4.45 |
| Random forest | 0.896 | 5.64 |

The simpler models led on this split. Logistic regression missed 13 of 64 customers who left and flagged 6 of 56 who stayed. For a retention campaign I'd compare the cost of those misses with the cost of unnecessary offers before changing the threshold.

Shuffling the plan column lowered AUC by 0.172 on average across ten repeats, more than tenure (0.108), monthly charge (0.086) or support calls (0.060). That measures model reliance, not causality. The samples are small and synthetic, so I would retest on later real records before making decisions.



I built this Streamlit app to compare predictions with outcomes I can check. The churn tab estimates which customers or products might be lost. The second tab lets you choose a column to predict in your own data.

For a quick example, select the built-in house price history, choose **price_lakhs** and train the model. Select the built-in new-house sample or upload [houses_new.csv](sample_data/houses_new.csv) to estimate prices for new properties.

## Churn analysis
- Choose a customer or product dataset and identify the column that marks a record as lost.
- Exclude ID columns or fields that would only be known after the outcome.
- Train a logistic regression pipeline with missing-value handling, scaling and one-hot encoding.
- Review recall, precision and ROC AUC on a held-out portion of the uploaded data.
- Estimate risk for a new case, inspect model-based feature contributions and compare simple what-if changes.

## Predict a column
- Upload historical data and choose a target column.
- Compare Ridge/logistic regression with a random forest using cross-validation.
- Upload new rows and download predictions.

## Recent checks
A small session-only panel keeps recent churn checks until the page is refreshed.

## Run locally

Use Python 3.12 (tested).

```bash
git clone https://github.com/som-sys/machine-learning-prediction-system.git
cd machine-learning-prediction-system
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install and launch:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Try the included sample files

All CSVs in `sample_data/` are synthetic examples, not real customer or property records.

| File | Where to use it |
|---|---|
| `customers.csv` | Churn tab → Customer |
| `products.csv` | Churn tab → Product |
| `customers_subscription.csv` | Churn tab → Customer, subscription scenario |
| `products_seasonal.csv` | Churn tab → Product, seasonal scenario |
| `houses_train.csv` | Predict anything → choose `price_lakhs` |
| `houses_new.csv` | Rows to predict after training |

## How the models work

For churn, rows with missing targets are removed and the selected target is converted to a binary label. The model uses a stratified train/test split; the displayed precision, recall and ROC AUC are calculated on the held-out rows.

For general prediction, the app treats a numeric target with many unique values as a regression task and other targets as classification. It compares two simple models using cross-validation and then fits the best-scoring pipeline on all labelled rows. The displayed score is a mean cross-validation score, not a separate final test-set result.

Preprocessing is fitted within each model pipeline so imputers, scalers and encoders are learned from the training folds.

## Limitations

- Churn analysis needs at least 10 examples in each target class.
- General prediction needs enough examples in every class to form cross-validation folds.
- The target-type heuristic is intentionally simple; choose the target carefully.
- Exclude identifiers and fields that leak information from after the event being predicted.
- Feature contributions and what-if comparisons describe model patterns, not causes or guarantees.
- These examples are for learning and exploration, not high-stakes business decisions.

## Tests

```bash
python -m pytest -q
```

## Project structure

| Path | Purpose |
|---|---|
| `app.py` | Main Streamlit interface |
| `churn.py` | Churn preparation, training, scoring and explanations |
| `churn_page.py`, `csv_page.py` | Churn and general-prediction tabs |
| `preprocessing.py` | Shared cleaning and model pipelines |
| `history.py` | Session-only recent checks |
| `style.css` | Small visual styling layer |
| `sample_data/` | Synthetic CSV examples |
| `tests/` | Automated model and input tests |


## A check on real measurements

I also ran the same preprocessing workflow on the [UCI Wine dataset](https://archive.ics.uci.edu/dataset/109/wine) by Aeberhard and Forina (CC BY 4.0), included with scikit-learn. This is a separate three-class task using 13 chemical measurements from 178 wines. Run `python wine_benchmark.py` locally.

With five stratified folds (seed 42), the majority baseline got 71/178 correct. Logistic regression got 175/178 and random forest got 174/178. A difference of one wine is too small for me to call a clear winner. Each prediction came from a model trained without that row. This exercise doesn't establish how well either model predicts churn.
