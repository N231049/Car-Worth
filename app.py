"""Optional local API: serves the site and uses carworth_model.joblib when trained."""
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="CarWorth local estimator")
model_path = ROOT / "carworth_model.joblib"
bundle = joblib.load(model_path) if model_path.exists() else None


class Car(BaseModel):
    make: str
    model: str
    variant: str = "Unknown"
    year: int
    km_driven: float
    city: str
    fuel: str
    transmission: str
    owners: int
    condition: str
    new_price: float


@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/model-status")
def status():
    return {"trained_model_loaded": bundle is not None}


@app.post("/predict")
def predict(car: Car):
    if bundle is None:
        raise HTTPException(503, "No trained model found. Use the browser's labeled baseline estimate or train a model first.")
    row = pd.DataFrame([car.model_dump()])[bundle["features"]]
    price = max(0, float(bundle["model"].predict(row)[0]))
    return {"price": price, "low": price * .88, "high": price * 1.12, "model": "trained local model", "currency": bundle["currency"]}

