from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status

from app.config import MODEL_PATH
from app.model_loader import ChurnModelService
from app.schemas import CustomerFeatures, HealthResponse, PredictionResponse


model_service = ChurnModelService(model_path=MODEL_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the ML model when the API starts.

    The app still starts if the model is missing, so /health can report the issue.
    The /predict endpoint will return 503 until a valid model is available.
    """
    try:
        model_service.load_model()
    except Exception as exc:
        model_service.startup_error = str(exc)

    yield


app = FastAPI(
    title="Churn Prediction API",
    description="REST API for serving a trained customer churn prediction model.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root() -> dict:
    return {
        "message": "Churn Prediction API",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    status_value = "ok" if model_service.is_loaded else "model_unavailable"

    return HealthResponse(
        status=status_value,
        model_loaded=model_service.is_loaded,
        model_path=str(model_service.model_path),
        model_error=model_service.startup_error,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerFeatures) -> PredictionResponse:
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Model is not available. "
                f"Startup error: {model_service.startup_error}"
            ),
        )

    try:
        result = model_service.predict(payload.model_dump())
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        ) from exc

    return PredictionResponse(**result)