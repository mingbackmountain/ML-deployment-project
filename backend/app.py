"""
FastAPI backend for loan classification.
Loads pickle model and serves prediction endpoint.
"""
import json
import pickle
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Paths
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "model.pkl"
CONFIG_PATH = MODEL_DIR / "config.json"

app = FastAPI(title="Loan Classification API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and config at startup
model = None
config = None


def load_artifacts():
    global model, config
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Run train_model.py first.")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(CONFIG_PATH) as f:
        config = json.load(f)


@app.on_event("startup")
def startup():
    load_artifacts()


class LoanInput(BaseModel):
    age: int
    gender: str
    occupation: str
    education_level: str
    marital_status: str
    income: float
    credit_score: int


class LoanPrediction(BaseModel):
    loan_status: str
    probability: float


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=LoanPrediction)
def predict(input_data: LoanInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    # Build DataFrame in same order as training
    import pandas as pd
    row = pd.DataFrame([{
        "age": input_data.age,
        "gender": input_data.gender,
        "occupation": input_data.occupation,
        "education_level": input_data.education_level,
        "marital_status": input_data.marital_status,
        "income": input_data.income,
        "credit_score": input_data.credit_score,
    }])

    pred = model.predict(row)[0]
    proba = model.predict_proba(row)[0]
    class_idx = list(model.classes_).index(pred)
    probability = float(proba[class_idx])

    return LoanPrediction(loan_status=pred, probability=probability)


# Serve frontend at /app (index.html, style.css, app.js with relative paths)
FRONTEND_DIR = ROOT / "frontend"
if FRONTEND_DIR.exists():
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import RedirectResponse

    app.mount("/app", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    @app.get("/")
    def index():
        return RedirectResponse(url="/app/")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
