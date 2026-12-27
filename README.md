# Predicting churn and house prices

I wanted to see when a more complicated model was worth using. On the sample data, logistic regression caught 51 of the 64 customers who left. The random forest caught 50. I'd want a larger test before choosing between them.

Try [customers.csv](sample_data/customers.csv) in the churn tab. For house prices, train on [houses_train.csv](sample_data/houses_train.csv), choose **price_lakhs** and try [houses_new.csv](sample_data/houses_new.csv).

[See the results on synthetic data](results.png)

## Run locally

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

[More about the data, methods and limitations](GUIDE.md)
