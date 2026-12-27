"""Compare models on fixed splits of the synthetic examples."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_auc_score, mean_absolute_error
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from preprocessing import make_pipeline_for

def evaluate(churn):
    data = pd.read_csv('sample_data/customers.csv' if churn else 'sample_data/houses_train.csv')
    y = data.pop('churn').eq('Yes') if churn else data.pop('price_lakhs')
    data = data.drop(columns=['customer_id'], errors='ignore')
    x, test, train_y, test_y = train_test_split(data, y, test_size=.2,
        random_state=42, stratify=y if churn else None)
    models = [LogisticRegression(max_iter=2000), RandomForestClassifier(random_state=42)] if churn else [
        Ridge(), RandomForestRegressor(random_state=42)]
    for model in models:
        pipe = make_pipeline_for(x,model).fit(x,train_y)
        pred = pipe.predict(test)
        print(type(model).__name__, len(test))
        if churn:
            print(roc_auc_score(test_y,pipe.predict_proba(test)[:,1]), confusion_matrix(test_y,pred))
            importance = permutation_importance(pipe,test,test_y,scoring='roc_auc',random_state=42,n_repeats=10)
            print(pd.Series(importance.importances_mean,index=x.columns))
        else:
            print(mean_absolute_error(test_y,pred))

if __name__ == '__main__':
    evaluate(True)
    evaluate(False)

