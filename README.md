# Churn Prediction API — Machine Learning Model Deployment with FastAPI

## Overview

This project serves a trained customer churn prediction model through a REST API built with FastAPI.

This project focuses on the inference side of machine learning. It does not train the model. It assumes that a trained model artifact already exists and is saved with `joblib`.

The model used by this API can come from a separate churn prediction training project, where the model was trained, evaluated, and saved as a scikit-learn pipeline.

## Short Description

FastAPI REST API for serving a trained customer churn prediction model with Pydantic validation, health checks, joblib model loading, and optional Docker support.

## Features

- FastAPI application for machine learning inference.
- `GET /health` endpoint to check API and model status.
- `POST /predict` endpoint for churn prediction.
- Input validation with Pydantic.
- Model loading with joblib.
- Prediction response with:
  - numeric prediction;
  - human-readable label;
  - churn probability when available;
  - model name when available.
- Simple Docker support.

## API Endpoints

### `GET /`

Returns a simple welcome message and available endpoints.

Example response:

```json
{
  "message": "Churn Prediction API",
  "docs": "/docs",
  "health": "/health",
  "predict": "/predict"
}
```

### `GET /health`

Checks whether the API is running and whether the model was loaded successfully.

Example response:

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_path": "models/best_model.joblib",
  "model_error": null
}
```

If the model file is missing or cannot be loaded, the endpoint returns a response similar to:

```json
{
  "status": "model_unavailable",
  "model_loaded": false,
  "model_path": "models/best_model.joblib",
  "model_error": "Model file not found at models/best_model.joblib. Place your trained joblib model in the models/ directory."
}
```

### `POST /predict`

Returns a churn prediction for a single customer.

The API expects raw customer features that match the training dataset before preprocessing. The saved model should ideally include the preprocessing pipeline and the estimator together.

Example request:

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 75.35,
  "TotalCharges": 905.3
}
```

Example response:

```json
{
  "prediction": 1,
  "label": "Churn",
  "churn_probability": 0.8533,
  "model_name": "logistic_regression"
}
```

The probability above is based on a local test using the sample request and a trained churn model. Different inputs or model versions may produce different results.

## Model Artifact

The API expects a trained model at:

```text
models/best_model.joblib
```

The model file is not included in the repository because trained model artifacts can be large and environment-specific.

Recommended artifact format:

```python
{
    "model": trained_model_or_pipeline,
    "metadata": {
        "best_model": "logistic_regression"
    },
    "feature_columns": [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges"
    ]
}
```

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Rocnarx/churn-prediction-api
cd churn-prediction-api
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```
### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the trained model

Place the trained model in:

```text
models/best_model.joblib
```

### 5. Start the API

```bash
python -m uvicorn app.main:app --reload
```

### Health check with curl

```bash
curl http://127.0.0.1:8000/health
```

### Prediction with curl

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d @sample_request.json
```

## How to Run with Docker

### 1. Build the Docker image

```bash
docker build -t churn-prediction-api .
```

### 2. Run the container

```bash
docker run --rm -p 8000:8000 churn-prediction-api
```

### 3. Test the API

```bash
curl http://127.0.0.1:8000/health
```

Prediction request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d @sample_request.json
```

## Project Structure

```text
churn-prediction-api/
│
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── main.py
│   ├── model_loader.py
│   └── schemas.py
│
├── models/
│   └── .gitkeep
│
├── sample_request.json
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

## Input Schema

The API expects the following customer fields:

| Field | Type | Example |
|---|---:|---|
| `gender` | string | `Female` |
| `SeniorCitizen` | integer | `0` |
| `Partner` | string | `Yes` |
| `Dependents` | string | `No` |
| `tenure` | integer | `12` |
| `PhoneService` | string | `Yes` |
| `MultipleLines` | string | `No` |
| `InternetService` | string | `Fiber optic` |
| `OnlineSecurity` | string | `No` |
| `OnlineBackup` | string | `Yes` |
| `DeviceProtection` | string | `No` |
| `TechSupport` | string | `No` |
| `StreamingTV` | string | `Yes` |
| `StreamingMovies` | string | `No` |
| `Contract` | string | `Month-to-month` |
| `PaperlessBilling` | string | `Yes` |
| `PaymentMethod` | string | `Electronic check` |
| `MonthlyCharges` | float | `75.35` |
| `TotalCharges` | float | `905.3` |

## Related Project

This API is designed to serve a model trained in a separate machine learning project:

```text
https://github.com/Rocnarx/customer-churn-prediction
```
