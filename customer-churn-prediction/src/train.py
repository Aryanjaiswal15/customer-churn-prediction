"""Train and compare classification models."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
NUM = ["tenure_months", "monthly_charges", "support_calls"]
CAT = ["contract", "internet_service"]

def main():
    # keep_default_na=False for text: "None" is a real internet category
    df = pd.read_csv(ROOT / "data" / "churn.csv", keep_default_na=False, na_values=[""])
    X, y = df[NUM + CAT], df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])

    models = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=7,
                                                class_weight="balanced", random_state=42)}
    rows, fitted, cv = [], {}, {}
    for name, model in models.items():
        pipe = Pipeline([("prep", prep), ("model", model)])
        cv[name] = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)
        pred, proba = pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1]
        fitted[name] = pipe
        rows.append({"model": name, "cv_roc_auc": cv[name],
                     "accuracy": accuracy_score(y_test, pred),
                     "precision": precision_score(y_test, pred),
                     "recall": recall_score(y_test, pred),
                     "f1": f1_score(y_test, pred),
                     "test_roc_auc": roc_auc_score(y_test, proba)})
    results = pd.DataFrame(rows).round(3)
    print(results.to_string(index=False))
    results.to_csv(ROOT / "images" / "results.csv", index=False)

    best = max(cv, key=cv.get)  # chosen by cross-validation, not by the test set
    print("Best model:", best)
    ConfusionMatrixDisplay.from_estimator(fitted[best], X_test, y_test,
                                          display_labels=["Stayed", "Churned"], cmap="Blues")
    plt.title(best)
    plt.tight_layout()
    plt.savefig(ROOT / "images" / "confusion_matrix.png", dpi=150)

if __name__ == "__main__":
    main()
