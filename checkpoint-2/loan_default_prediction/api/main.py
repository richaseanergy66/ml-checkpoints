from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from api.schema import LoanApplication
from api.features import add_engineered_features  # noqa: F401  (needed so joblib can resolve it)


# --- Load the artifact ONCE at startup (not per request — that would be slow) ---
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
artifact = joblib.load(MODELS_DIR / "loan_default_model.joblib")
model = artifact["model"]
THRESHOLD = artifact["threshold"]
RAW_FEATURES = artifact["raw_features"]

app = FastAPI(
    title="Loan Default Prediction API",
    description="Predicts the probability that a loan applicant will default.",
    version="1.0",
)

@app.get("/")
def health():
    """Simple health check."""
    return {"status": "ok", "threshold": THRESHOLD}

@app.post("/predict")
def predict(application: LoanApplication):
    # Pydantic already validated the input. Turn it into a one-row DataFrame
    # with columns in the exact order the pipeline expects.
    row = pd.DataFrame([application.model_dump()])[RAW_FEATURES]

    # The pipeline does FE + preprocessing + prediction internally.
    probability = float(model.predict_proba(row)[0, 1])

    # Apply the BUSINESS-TUNED threshold (0.44), not a naive 0.5.
    will_default = probability >= THRESHOLD

    return {
        "default_probability": round(probability, 4),
        "threshold_used": THRESHOLD,
        "prediction": "Default" if will_default else "No Default",
        "risk_level": (
            "High" if probability >= 0.6
            else "Medium" if probability >= THRESHOLD
            else "Low"
        ),
    }
