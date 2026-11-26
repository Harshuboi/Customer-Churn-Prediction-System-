import argparse
import os
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def make_demo_data(n=1200, seed=42):
    """Create synthetic data solely to demonstrate the pipeline."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 72, n)
    monthly = rng.normal(70, 25, n).clip(18, 180)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55,.25,.20])
    internet = rng.choice(["Fiber", "DSL", "None"], n)
    logit = -2.0 + (tenure < 12)*1.2 + (contract == "Month-to-month")*1.5 + (monthly > 90)*.5
    prob = 1/(1+np.exp(-logit))
    churn = rng.binomial(1, prob)
    return pd.DataFrame({
        "Tenure": tenure, "MonthlyCharges": monthly.round(2),
        "Contract": contract, "InternetService": internet,
        "Churn": churn
    })

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/churn.csv")
    parser.add_argument("--target", default="Churn")
    args = parser.parse_args()

    if os.path.exists(args.data):
        df = pd.read_csv(args.data)
        print(f"Loaded data: {args.data}")
    else:
        print("Input CSV not found. Using synthetic demo data (not real customer data).")
        df = make_demo_data()
        os.makedirs("data", exist_ok=True)
        df.to_csv("data/demo_churn.csv", index=False)

    if args.target not in df.columns:
        raise ValueError(f"Target '{args.target}' not found. Available columns: {list(df.columns)}")
    df = df.drop_duplicates().dropna(subset=[args.target])
    y = df[args.target]
    X = df.drop(columns=[args.target])
    if y.dtype == object:
        y = y.astype(str).str.strip().map({"Yes":1, "No":0, "yes":1, "no":0}).fillna(y)
    if y.nunique() < 2:
        raise ValueError("Target must contain at least two classes.")

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                 ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer([("num", numeric_pipe, numeric),
                                     ("cat", categorical_pipe, categorical)])
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=250, class_weight="balanced",
                                               random_state=42, n_jobs=-1)
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=.05,
                                           eval_metric="logloss", random_state=42)
    except ImportError:
        print("xgboost not installed; skipping XGBoost model.")

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, random_state=42, stratify=stratify)
    results = {}
    fitted = {}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        scores = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, average="binary", pos_label=1, zero_division=0)) if set(pd.Series(y_test).unique()) <= {0,1} else float(precision_score(y_test,pred,average="weighted",zero_division=0)),
            "recall": float(recall_score(y_test, pred, average="binary", pos_label=1, zero_division=0)) if set(pd.Series(y_test).unique()) <= {0,1} else float(recall_score(y_test,pred,average="weighted",zero_division=0)),
            "f1": float(f1_score(y_test, pred, average="weighted", zero_division=0))
        }
        try:
            scores["roc_auc"] = float(roc_auc_score(y_test, pipe.predict_proba(X_test)[:,1]))
        except Exception:
            pass
        results[name] = scores
        fitted[name] = pipe
        print(name, scores)

    best_name = max(results, key=lambda name: results[name]["f1"])
    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(fitted[best_name], "artifacts/churn_model.joblib")
    with open("artifacts/metrics.json", "w") as f:
        json.dump({"best_model": best_name, "metrics": results}, f, indent=2)
    print(f"Saved best model ({best_name}) to artifacts/churn_model.joblib")

if __name__ == "__main__":
    main()
