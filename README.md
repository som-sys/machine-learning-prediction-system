# ML Prediction System

A Streamlit app that estimates which customers or products you are likely to lose, and can
also predict any column from your own CSV.

## Features
- **Churn:** switch between customers and products, upload past data and see the risk for one
  case, the main factors behind it and what-if comparisons.
- **Predict anything:** compares a linear model with a random forest and predicts new rows.
- **Recent checks:** a floating list of your latest results, cleared when the page is refreshed.

## Run it
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

## Try it with the sample data
All files in `sample_data/` are randomly generated for testing. They are not real records.

| File | Where to use it |
|---|---|
| `customers.csv` | Churn, Customer |
| `products.csv` | Churn, Product |
| `houses_train.csv` | Predict anything: choose `price_lakhs`, then Train |
| `houses_new.csv` | Predict anything: the rows to predict |

## Project layout
| File | What it does |
|---|---|
| `app.py` | Page layout |
| `churn_page.py`, `csv_page.py` | The two tabs |
| `churn.py` | Churn model, scores and explanations |
| `preprocessing.py` | Data cleaning shared by both tabs |
| `history.py` | Recent checks box |
| `style.css` | Colours and layout |
| `tests/` | Model test (`python -m pytest`) |

## How it works
The churn model is logistic regression, scored on 20% of rows held back from training.
Missing values are filled in, numbers are scaled and text columns are one-hot encoded.

## Limitations
- The churn column needs two values, with at least 10 rows of each.
- What-if results reflect patterns in past data, not proof of cause.
- Columns only known after a customer left will make results look falsely good.

## Credits
Built with Python, scikit-learn and Streamlit, with help from an AI assistant.
