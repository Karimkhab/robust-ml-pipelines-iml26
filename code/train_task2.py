import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import HistGradientBoostingClassifier
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from submission_helper import save_task2_model



def pipeline():
    # load train df
    df = pd.read_csv("datasets/task2_train.csv")

    X, y = df.drop(columns=["y"]).values,  df["y"].values

    # declare GD model
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif, k=15)),
        ("clf", HistGradientBoostingClassifier(random_state = 42))
    ])
    model.fit(X, y)

    save_task2_model(model, 'task2_model.pkl')


if __name__ == "__main__":
    pipeline()
