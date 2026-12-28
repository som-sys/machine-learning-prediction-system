# Portfolio update

The churn model, preprocessing pipeline, comparison algorithms, evaluation scripts and original CSV files are unchanged.

## Existing source changes

- `churn_page.py`: imports a new sample-file helper and replaces the upload-only input with an upload-or-sample selector. The existing file parsing, target selection, training, risk and what-if logic is untouched.
- `csv_page.py`: connects the same helper for training and scoring CSV inputs. Built-in scoring rows are offered when using the matching house-history sample. User uploads retain their original workflow. No changes to `best_model` or the underlying models.

## Supporting additions

- Two new synthetic churn scenarios, plus direct access to the four original examples.
- CSV downloads from the sample selector and new app/sample tests.
- Expanded README, updated guide and screenshots captured from the running local app.
- Direct dependencies pinned to the tested versions.

Run `python -m pytest -q` for verification.

## Cloud deployment

The [live Streamlit app](https://machine-learning-prediction-system-jwrrt7ycufeon3m9fsbwnh.streamlit.app/) was verified after updating Python-version-specific dependency pins. The original Python 3.12 test pins are retained; the existing Python 3.14 cloud runtime uses the compatible pandas, NumPy and scikit-learn versions observed in its installation logs. The deployed sample workflows were exercised in the browser.
