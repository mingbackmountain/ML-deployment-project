"""
Performance test for the loan classification model.
Evaluates the trained model with classification metrics and optionally saves a report.
"""
import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

# Paths
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "dataset" / "loan.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "model.pkl"
CONFIG_PATH = MODEL_DIR / "config.json"
REPORT_PATH = MODEL_DIR / "performance_report.json"


def load_model_and_data():
    """Load trained model, config, and dataset."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Run train_model.py first.")

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(CONFIG_PATH) as f:
        config = json.load(f)

    df = pd.read_csv(DATA_PATH)
    feature_cols = config["num_features"] + config["cat_features"]
    X = df[feature_cols]
    y = df[config["target"]]

    return model, config, X, y


def evaluate_performance(model, X, y, random_state=42):
    """
    Evaluate model performance using the same train/test split as training.
    Returns dict of metrics and (y_test, y_pred) for reporting.
    """
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    # ROC-AUC: binarize labels to avoid pos_label compatibility issues across sklearn versions
    if len(model.classes_) == 2:
        y_test_bin = (y_test == model.classes_[1]).astype(int)
        auc = roc_auc_score(y_test_bin, y_proba[:, 1])
    else:
        auc = roc_auc_score(y_test, y_proba, multi_class="ovr")

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=list(model.classes_))

    return {
        "accuracy": float(accuracy),
        "roc_auc": float(auc),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "class_labels": list(model.classes_),
        "n_test_samples": int(len(y_test)),
    }, y_test, y_pred


def main():
    print("Loading model and data...")
    model, config, X, y = load_model_and_data()

    print("\nRunning performance evaluation...")
    metrics, y_test, y_pred = evaluate_performance(model, X, y)

    # Print human-readable report
    print("\n" + "=" * 60)
    print("MODEL PERFORMANCE REPORT")
    print("=" * 60)
    print(f"\nAccuracy:  {metrics['accuracy']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"Test set size: {metrics['n_test_samples']} samples")

    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("--- Confusion Matrix ---")
    print(f"Labels (rows=true, cols=pred): {metrics['class_labels']}")
    for i, row in enumerate(metrics["confusion_matrix"]):
        print(f"  {row}")

    # Save report
    with open(REPORT_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nReport saved to: {REPORT_PATH}")
    return metrics


if __name__ == "__main__":
    main()
