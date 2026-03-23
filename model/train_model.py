"""
Train loan classification model and save as pickle.
Uses proper scaling (StandardScaler) and encoding (OneHotEncoder).
"""
import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

# Paths (model/ is one level down from root)
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "dataset" / "loan.csv"
MODEL_DIR = ROOT / "models"

# Feature config
NUM_FEATURES = ["age", "income", "credit_score"]
CAT_FEATURES = ["gender", "occupation", "education_level", "marital_status"]
TARGET = "loan_status"


def main():
    MODEL_DIR.mkdir(exist_ok=True)

    # Load data
    df = pd.read_csv(DATA_PATH)
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )

    # Model
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )

    # Train
    model.fit(X_train, y_train)

    # Evaluate
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"CV Accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
    print(f"Test Accuracy: {model.score(X_test, y_test):.3f}")

    # Save model
    with open(MODEL_DIR / "model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open(MODEL_DIR / "preprocessor.pkl", "wb") as f:
        pickle.dump(preprocessor, f)

    config = {
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
        "target": TARGET,
        "target_classes": list(model.classes_),
    }
    with open(MODEL_DIR / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nSaved: {MODEL_DIR}/model.pkl, preprocessor.pkl, config.json")


if __name__ == "__main__":
    main()
