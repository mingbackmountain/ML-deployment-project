# Loan Classification - End-to-End ML Project

Binary loan approval classifier with EDA, model training, backend API, and frontend.

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run EDA (optional)

Open and run `notebooks/eda.ipynb` in Jupyter.

### 3. Train model (creates pickle files)

```bash
python model/train_model.py
```

Output: `models/model.pkl`, `models/preprocessor.pkl`, `models/config.json`

### 4. Start backend

```bash
cd backend && uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### 5. Open frontend

Open **http://localhost:8000** in a browser (redirects to `/app/`).

## Project Structure

| Path | Description |
|------|-------------|
| `dataset/loan.csv` | Loan dataset |
| `notebooks/eda.ipynb` | EDA (Jupyter notebook) |
| `model/train_model.py` | Model development & pickle export |
| `models/` | model.pkl, preprocessor.pkl, config.json |
| `backend/app.py` | FastAPI prediction API |
| `frontend/` | Simple HTML & JavaScript |

## Docker

**Prerequisites:**
1. Run `python model/train_model.py` to generate `models/` artifacts
2. Run Docker commands from the project root (`Assignment_3/`)

```bash
# Build (from project root)
docker build -t loan-classifier .

# Run
docker run -p 8000:8000 loan-classifier
```

**Access the app:**
- Open **http://localhost:8000** in your browser (redirects to `/app/`)
- Or go directly to **http://localhost:8000/app/**

### Push to Docker Hub

```bash
# Log in
docker login

# Tag with your Docker Hub username
docker tag loan-classifier YOUR_USERNAME/loan-classifier:latest

# Push
docker push YOUR_USERNAME/loan-classifier:latest
```

Pull and run:
```bash
docker pull YOUR_USERNAME/loan-classifier:latest
docker run -p 8000:8000 YOUR_USERNAME/loan-classifier:latest
```

**Deploy on custom port** (e.g. 6200 on server 192.41.170.112):
```bash
docker run -p 6200:8000 mrtaurus/loan-classifier:latest
# App runs at http://192.41.170.112:6200/
```

## API

- `POST /predict` — JSON body with `age`, `gender`, `occupation`, `education_level`, `marital_status`, `income`, `credit_score`
- `GET /health` — Health check
