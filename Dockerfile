# 1. Use a lightweight Python base
FROM python:3.9-slim

# 2. Set the working directory
WORKDIR /app

# 3. Copy requirements and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy the model artifacts, backend app, and frontend
COPY backend/ ./backend/
COPY models/ ./models/
COPY frontend/ ./frontend/

# 5. Open port 8000
EXPOSE 8000

# 6. Run the app
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
