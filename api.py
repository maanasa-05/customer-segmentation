"""FastAPI REST service for Customer Segmentation inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.segmentation import load_artifacts, predict_customer_segment


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

app = FastAPI(
    title="Customer Segmentation API",
    description="Unsupervised ML inference API serving K-Means and Hierarchical customer segments.",
    version="1.0.0",
)


class CustomerFeatures(BaseModel):
    Age: float = Field(..., ge=18, le=100, json_schema_extra={"example": 32})
    Annual_Income_k: float = Field(..., ge=0, json_schema_extra={"example": 88.0})
    Spending_Score: float = Field(..., ge=1, le=100, json_schema_extra={"example": 82.0})
    Purchase_Frequency: float = Field(..., ge=0, json_schema_extra={"example": 18})
    Avg_Order_Value: float = Field(..., ge=0, json_schema_extra={"example": 210.0})


def _get_bundle() -> dict[str, Any]:
    if not (MODELS_DIR / "metadata.json").exists():
        raise HTTPException(
            status_code=503,
            detail="Model artifacts not found. Run `python train.py` first.",
        )
    return load_artifacts(MODELS_DIR)


@app.get("/health")
def health() -> dict[str, Any]:
    bundle = _get_bundle()
    meta = bundle["metadata"]
    return {
        "status": "ok",
        "n_clusters": meta["n_clusters"],
        "features": meta["features"],
    }


@app.get("/clusters")
def clusters() -> dict[str, Any]:
    bundle = _get_bundle()
    meta = bundle["metadata"]
    return {
        "n_clusters": meta["n_clusters"],
        "metrics": meta["metrics"],
        "personas": meta["personas"],
    }


@app.post("/predict")
def predict(payload: CustomerFeatures) -> dict[str, Any]:
    bundle = _get_bundle()
    meta = bundle["metadata"]
    features = meta["features"]
    input_dict = payload.model_dump()

    return predict_customer_segment(
        customer_input=input_dict,
        features=features,
        scaler=bundle["scaler"],
        kmeans_model=bundle["kmeans_model"],
        hierarchical_centroids_scaled=bundle["hierarchical_centroids"],
        personas=meta["personas"],
    )
