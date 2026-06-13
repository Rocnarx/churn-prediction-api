import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

MODEL_PATH = Path(os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))