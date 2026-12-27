"""Out-of-fold predictions on the UCI Wine recognition dataset."""
from sklearn.datasets import load_wine
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from preprocessing import make_pipeline_for


if __name__ == '__main__':
    x, y = load_wine(return_X_y=True, as_frame=True)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for model in [DummyClassifier(strategy='most_frequent'), LogisticRegression(max_iter=2000),
                  RandomForestClassifier(random_state=42)]:
        predictions = cross_val_predict(make_pipeline_for(x, model), x, y, cv=folds)
        print(type(model).__name__, accuracy_score(y, predictions))
        print(confusion_matrix(y, predictions))

