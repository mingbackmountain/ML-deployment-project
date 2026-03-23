# Loan Classification - End-to-End ML Project Plan

## Dataset Overview
- **File**: `dataset/loan.csv` (~60 rows)
- **Target**: `loan_status` (Approved / Denied) — binary classification
- **Features**:
  - **Numerical**: `age`, `income`, `credit_score`
  - **Categorical**: `gender`, `occupation`, `education_level`, `marital_status`

---

## Phase 1: Exploratory Data Analysis (EDA)

**File**: `notebooks/eda.ipynb` (Jupyter notebook)

### Tasks
1. **Load & inspect**: shape, dtypes, missing values, duplicates
2. **Target distribution**: class balance (Approved vs Denied)
3. **Numerical analysis**:
   - Descriptive stats (age, income, credit_score)
   - Correlation with `loan_status`
   - Outliers (boxplots, IQR)
4. **Categorical analysis**:
   - Value counts per category
   - Relationship with approval rate
5. **Insights**:
   - Which features most influence approval?
   - Patterns (e.g., higher income + credit_score → Approved)
6. **Preprocessing decisions**:
   - Scaling: StandardScaler or MinMaxScaler for numericals
   - Encoding: OneHotEncoder or LabelEncoder for categoricals
   - Train/test split (stratified)

---

## Phase 2: Model Build & Training

**File**: `model/train_model.py`

### Tasks
1. Load cleaned/preprocessed data (or pipeline from EDA)
2. Define preprocessing pipeline:
   - Numerical: StandardScaler
   - Categorical: OneHotEncoder (handle unknown)
3. Model: LogisticRegression, RandomForest, or XGBoost
4. Cross-validation for evaluation
5. Save artifacts to `models/`:
   - `model.pkl` — trained model
   - `preprocessor.pkl` — scaler + encoder pipeline
   - `config.json` — feature names, target mapping

---

## Phase 3: Backend API

**File**: `backend/app.py` (FastAPI)

### Endpoints
- `POST /predict` — accepts JSON with loan features, returns classification
- `GET /health` — health check

### Logic
1. Load model + preprocessor from pickle
2. Validate input schema (age, gender, occupation, etc.)
3. Preprocess → predict → return `{ "loan_status": "Approved"|"Denied", "probability": float }`

---

## Phase 4: Frontend

**File**: `frontend/index.html` (+ CSS/JS) — simple HTML & JavaScript

### UI
- Form with inputs for:
  - age (number)
  - gender (dropdown)
  - occupation (dropdown)
  - education_level (dropdown)
  - marital_status (dropdown)
  - income (number)
  - credit_score (number)
- Submit button → calls backend `/predict`
- Display result: Approved/Denied + confidence

---

## Project Structure

```
Assignment_3/
├── dataset/
│   └── loan.csv
├── notebooks/
│   └── eda.ipynb          # EDA (Jupyter notebook)
├── model/
│   └── train_model.py     # Model development & pickle export
├── models/
│   ├── model.pkl
│   ├── preprocessor.pkl
│   └── config.json
├── backend/
│   └── app.py             # FastAPI
├── frontend/
│   ├── index.html         # Simple HTML & JavaScript
│   ├── style.css
│   └── app.js
├── requirements.txt
└── PROJECT_PLAN.md
```

---

## Dependencies

- Python 3.8+
- pandas, numpy, scikit-learn
- FastAPI / Flask, uvicorn
- (Optional) Jupyter for EDA
