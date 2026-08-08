from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.model_utils import (
    REPORT_DIR,
    clean_data,
    load_dataset,
    save_metrics,
    save_model,
)

RANDOM_STATE = 42


def build_preprocessor(X):
    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    numerical = X.select_dtypes(exclude=["object"]).columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred, pos_label="Yes"), 4),
        "recall": round(recall_score(y_test, pred, pos_label="Yes"), 4),
        "f1_score": round(f1_score(y_test, pred, pos_label="Yes"), 4),
        "roc_auc": round(roc_auc_score((y_test == "Yes").astype(int), probability), 4),
        "classification_report": classification_report(
            y_test, pred, output_dict=True
        ),
    }


def main():
    print("Loading dataset...")
    df = clean_data(load_dataset())

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    preprocessor = build_preprocessor(X_train)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results = {}
    fitted_models = {}

    for name, estimator in models.items():
        print(f"Training {name}...")
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        results[name] = evaluate(pipeline, X_test, y_test)
        fitted_models[name] = pipeline

    best_name = max(results, key=lambda name: results[name]["roc_auc"])
    best_model = fitted_models[best_name]

    save_model(best_model)

    # Save a clean metrics summary.
    summary = {
        name: {
            k: v
            for k, v in metrics.items()
            if k != "classification_report"
        }
        for name, metrics in results.items()
    }
    summary["best_model"] = best_name
    save_metrics(summary)

    # Confusion matrix for the selected model.
    best_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, best_pred, labels=["No", "Yes"])

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted No", "Predicted Yes"],
        yticklabels=["Actual No", "Actual Yes"],
    )
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    REPORT_DIR.mkdir(exist_ok=True)
    plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    print("\nModel comparison:")
    for name, metrics in summary.items():
        if isinstance(metrics, dict):
            print(
                f"{name}: "
                f"Accuracy={metrics['accuracy']:.4f}, "
                f"F1={metrics['f1_score']:.4f}, "
                f"ROC-AUC={metrics['roc_auc']:.4f}"
            )

    print(f"\nBest model: {best_name}")
    print("Saved model: models/churn_pipeline.joblib")
    print("Saved metrics: reports/metrics.json")


if __name__ == "__main__":
    main()
