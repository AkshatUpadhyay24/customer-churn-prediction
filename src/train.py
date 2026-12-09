"""
Customer Churn Prediction - reproducible training script.

Mirrors notebooks/01_EDA.ipynb: cleans data, trains Logistic Regression,
Random Forest and XGBoost, evaluates them, saves the chosen pipeline to
models/churn_model.joblib and writes report artefacts to reports/.

Run from the project root:
    python src/train.py
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Customer_churn_data.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"
REPORTS_DIR = BASE_DIR / "reports"
SELECTED_MODEL = "Random Forest"
RANDOM_STATE = 42


def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # The 11 missing TotalCharges rows all have tenure == 0 (brand-new customers)
    missing = df["TotalCharges"].isnull()
    assert (df.loc[missing, "tenure"] == 0).all(), "Unexpected missing TotalCharges"
    df.loc[missing, "TotalCharges"] = 0
    return df.drop(columns=["customerID"])


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numerical = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numerical]
    return ColumnTransformer([
        ("numerical", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                ("scaler", StandardScaler())]), numerical),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("encoder", OneHotEncoder(handle_unknown="ignore"))]),
         categorical),
    ])


def main() -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    df = load_and_clean(DATA_PATH)
    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_split=10,
            min_samples_leaf=4, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=scale_pos_weight,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
    }

    trained, rows = {}, []
    for name, clf in models.items():
        pipe = Pipeline([("preprocessor", build_preprocessor(X_train)),
                         ("classifier", clf)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        trained[name] = pipe
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1 Score": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, prob),
        })

    results = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
    results.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    print("\nModel comparison:\n", results.round(4).to_string(index=False))

    best = trained[SELECTED_MODEL]
    pred = best.predict(X_test)
    cm = confusion_matrix(y_test, pred)
    print(f"\n{SELECTED_MODEL} confusion matrix:\n{cm}")
    print(classification_report(y_test, pred, target_names=["No Churn", "Churn"]))
    (REPORTS_DIR / "classification_report.txt").write_text(
        classification_report(y_test, pred, target_names=["No Churn", "Churn"]),
        encoding="utf-8")

    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title(f"{SELECTED_MODEL} - Confusion Matrix")
    plt.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close()

    perm = permutation_importance(best, X_test, y_test, scoring="roc_auc",
                                  n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    top10 = (pd.DataFrame({"Feature": X_test.columns,
                           "Importance": perm.importances_mean,
                           "Std": perm.importances_std})
             .sort_values("Importance", ascending=False).head(10))
    top10.to_csv(REPORTS_DIR / "top_10_features.csv", index=False)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=top10, x="Importance", y="Feature", hue="Feature",
                palette="viridis", legend=False)
    plt.title("Top 10 Features Influencing Customer Churn")
    plt.xlabel("Permutation importance (ROC-AUC decrease)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "feature_importance.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("\nTop 10 features:\n", top10.round(4).to_string(index=False))

    joblib.dump(best, MODEL_PATH)
    print(f"\nSaved {SELECTED_MODEL} pipeline to {MODEL_PATH}")


if __name__ == "__main__":
    main()
