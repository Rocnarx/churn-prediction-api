from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd


class ChurnModelService:
    """
    Service responsible for loading the trained model and running predictions.
    """

    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.model: Optional[Any] = None
        self.metadata: dict = {}
        self.feature_columns: Optional[list[str]] = None
        self.startup_error: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load_model(self) -> None:
        """
        Load the model artifact from disk.

        Supported formats:
        1. A plain scikit-learn model or pipeline.
        2. A dictionary with:
           - "model": trained model or pipeline
           - "metadata": optional metadata
           - "feature_columns": optional expected input columns
        """
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {self.model_path}. "
                "Place your trained joblib model in the models/ directory."
            )

        artifact = joblib.load(self.model_path)

        if isinstance(artifact, dict) and "model" in artifact:
            self.model = artifact["model"]
            self.metadata = artifact.get("metadata", {})
            self.feature_columns = artifact.get("feature_columns")
        else:
            self.model = artifact
            self.metadata = {}
            self.feature_columns = None

        self.startup_error = None

    def predict(self, features: dict) -> dict:
        """
        Run prediction for a single customer.
        """
        if self.model is None:
            raise RuntimeError("Model is not loaded.")

        input_df = pd.DataFrame([features])

        if self.feature_columns:
            missing_columns = [
                column for column in self.feature_columns if column not in input_df.columns
            ]

            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")

            input_df = input_df[self.feature_columns]

        prediction = int(self.model.predict(input_df)[0])

        churn_probability = None

        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(input_df)[0]

            if len(probabilities) > 1:
                churn_probability = float(probabilities[1])
            else:
                churn_probability = float(probabilities[0])

        label = "Churn" if prediction == 1 else "No Churn"

        return {
            "prediction": prediction,
            "label": label,
            "churn_probability": (
                round(churn_probability, 4)
                if churn_probability is not None
                else None
            ),
            "model_name": self.metadata.get("best_model"),
        }