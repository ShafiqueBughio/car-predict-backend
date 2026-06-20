"""
CarPredict AI — FastAPI Backend
================================
Loads the trained Random Forest model and exposes three endpoints:
  POST /predict  — predict selling price for a given car
  GET  /cars     — return paginated/filtered dataset records
  GET  /analytics — return aggregated stats for charts
"""

import os
import pickle
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "car_price_model.pkl"
COLUMNS_PATH = BASE_DIR / "columns.pkl"
CSV_PATH = BASE_DIR / "usedCars_dataset.csv"

# ---------------------------------------------------------------------------
# Load model artifacts at startup (once)
# ---------------------------------------------------------------------------
print("Loading model artifacts…")
with open(MODEL_PATH, "rb") as f:
    MODEL = pickle.load(f)

with open(COLUMNS_PATH, "rb") as f:
    TRAINING_COLUMNS: list[str] = list(pickle.load(f))

print(f"  Model: {type(MODEL).__name__}")
print(f"  Features: {len(TRAINING_COLUMNS)} columns")

# ---------------------------------------------------------------------------
# Dataset (optional — needed for /cars and /analytics)
# ---------------------------------------------------------------------------
DF: Optional[pd.DataFrame] = None
if CSV_PATH.exists():
    DF = pd.read_csv(CSV_PATH)
    print(f"  Dataset: {len(DF)} rows loaded from {CSV_PATH.name}")
else:
    print(f"  WARNING: {CSV_PATH.name} not found — /cars and /analytics will return 503")

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="CarPredict AI",
    description="Used car price prediction using a trained Random Forest model.",
    version="1.0.0",
)

# CORS — reads ALLOWED_ORIGINS env var in production, defaults to * for dev
# Set ALLOWED_ORIGINS=https://your-frontend.vercel.app on Render
_raw_origins = os.getenv("ALLOWED_ORIGINS", "*")
ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",")] if _raw_origins != "*" else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    """Matches the PredictInput shape sent by the React frontend."""
    company: str = Field(..., example="Maruti")
    model: str = Field(..., example="Swift")        # car model name
    year: int = Field(..., ge=1990, le=2030, example=2018)
    km_driven: float = Field(..., ge=0, example=45000)
    fuel: str = Field(..., example="Petrol")        # Petrol | Diesel | CNG | LPG | Electric
    transmission: str = Field(..., example="Manual")  # Manual | Automatic
    owner: str = Field(..., example="First Owner")
    seller_type: str = Field(..., example="Individual")
    mileage: float = Field(..., ge=0, example=21.4)
    engine: float = Field(..., ge=0, example=1197)
    max_power: float = Field(..., ge=0, example=82)
    seats: int = Field(..., ge=2, le=10, example=5)


class PredictResponse(BaseModel):
    predicted_price: float
    predicted_price_lakh: float


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------

# Current year for vehicle_age calculation
CURRENT_YEAR = 2024

def preprocess(req: PredictRequest) -> pd.DataFrame:
    """
    Replicates the exact preprocessing from ML_Midterm_Code.py:
      1. Build raw feature dict (same column names as training CSV)
      2. Derive vehicle_age from year
      3. Compose car_name = "<company> <model>"
      4. pd.get_dummies  →  align to TRAINING_COLUMNS  →  fill missing with 0
    """
    car_name = f"{req.company} {req.model}"
    vehicle_age = CURRENT_YEAR - req.year

    # Build a one-row DataFrame with the same raw column structure as the
    # original training CSV (before get_dummies).
    raw = pd.DataFrame([{
        "vehicle_age":      vehicle_age,
        "km_driven":        req.km_driven,
        "mileage":          req.mileage,
        "engine":           req.engine,
        "max_power":        req.max_power,
        "seats":            req.seats,
        "car_name":         car_name,
        "brand":            req.company,
        "model":            req.model,
        "seller_type":      req.seller_type,
        "fuel_type":        req.fuel,          # frontend sends "fuel", model expects "fuel_type"
        "transmission_type": req.transmission,  # frontend sends "transmission"
    }])

    # One-hot encode — drop_first=True to match training
    encoded = pd.get_dummies(raw, drop_first=True)

    # Align to the exact column order used at training time.
    # Columns present in training but absent here → 0 (unseen category).
    # Columns present here but absent in training → dropped.
    encoded = encoded.reindex(columns=TRAINING_COLUMNS, fill_value=0)

    # The training set had an 'Unnamed: 0' index column; if present, zero it.
    if "Unnamed: 0" in encoded.columns:
        encoded["Unnamed: 0"] = 0

    return encoded


# ---------------------------------------------------------------------------
# POST /predict
# ---------------------------------------------------------------------------

@app.post("/predict", response_model=PredictResponse, summary="Predict car selling price")
def predict_price(req: PredictRequest):
    """
    Receive car details, apply the same preprocessing used during training,
    run the Random Forest model, and return the predicted selling price.
    """
    try:
        features = preprocess(req)
        price = float(MODEL.predict(features)[0])
        # Guard against negative predictions (edge cases)
        price = max(price, 0.0)
        return PredictResponse(
            predicted_price=round(price, 2),
            predicted_price_lakh=round(price / 100_000, 4),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


# ---------------------------------------------------------------------------
# GET /cars
# ---------------------------------------------------------------------------

@app.get("/cars", summary="Return dataset records for Dataset Explorer")
def get_cars(
    page: int = Query(default=1, ge=1, description="1-indexed page number"),
    page_size: int = Query(default=50, ge=1, le=500, alias="pageSize"),
    company: Optional[str] = Query(default=None, description="Filter by brand/company"),
    fuel: Optional[str] = Query(default=None, description="Filter by fuel type"),
    transmission: Optional[str] = Query(default=None, description="Filter by transmission"),
    search: Optional[str] = Query(default=None, description="Search in car name"),
):
    if DF is None:
        raise HTTPException(
            status_code=503,
            detail="Dataset not available. Place usedCars_dataset.csv in the Backend folder.",
        )

    df = DF.copy()

    # ---------- filters ----------
    if company and company.lower() != "all":
        if "brand" in df.columns:
            df = df[df["brand"].str.lower() == company.lower()]
        elif "car_name" in df.columns:
            df = df[df["car_name"].str.lower().str.startswith(company.lower())]

    if fuel and fuel.lower() != "all":
        col = "fuel_type" if "fuel_type" in df.columns else "fuel"
        if col in df.columns:
            df = df[df[col].str.lower() == fuel.lower()]

    if transmission and transmission.lower() != "all":
        col = "transmission_type" if "transmission_type" in df.columns else "transmission"
        if col in df.columns:
            df = df[df[col].str.lower() == transmission.lower()]

    if search:
        q = search.strip().lower()
        if "car_name" in df.columns:
            df = df[df["car_name"].str.lower().str.contains(q, na=False)]

    total = len(df)
    start = (page - 1) * page_size
    end = start + page_size
    page_df = df.iloc[start:end]

    # ---------- build response rows ----------
    rows = []
    for idx, row in page_df.iterrows():
        year = CURRENT_YEAR - int(row.get("vehicle_age", 0)) if "vehicle_age" in row else None
        entry = {
            "id":            int(idx),
            "car_name":      row.get("car_name", ""),
            "brand":         row.get("brand", ""),
            "model":         row.get("model", ""),
            "year":          year,
            "km_driven":     _safe_int(row.get("km_driven")),
            "fuel":          row.get("fuel_type", row.get("fuel", "")),
            "transmission":  row.get("transmission_type", row.get("transmission", "")),
            "seller_type":   row.get("seller_type", ""),
            "mileage":       _safe_float(row.get("mileage")),
            "engine":        _safe_float(row.get("engine")),
            "max_power":     _safe_float(row.get("max_power")),
            "seats":         _safe_int(row.get("seats")),
            "selling_price": _safe_float(row.get("selling_price")),
            "owner":         row.get("owner", ""),
        }
        rows.append(entry)

    return {
        "total":     total,
        "page":      page,
        "page_size": page_size,
        "pages":     math.ceil(total / page_size),
        "data":      rows,
    }


# ---------------------------------------------------------------------------
# GET /analytics
# ---------------------------------------------------------------------------

@app.get("/analytics", summary="Return aggregated statistics for charts")
def get_analytics():
    if DF is None:
        raise HTTPException(
            status_code=503,
            detail="Dataset not available. Place usedCars_dataset.csv in the Backend folder.",
        )

    df = DF.copy()

    # Reconstruct year from vehicle_age if needed
    if "vehicle_age" in df.columns and "year" not in df.columns:
        df["year"] = CURRENT_YEAR - df["vehicle_age"]

    # Normalise column aliases
    fuel_col = "fuel_type" if "fuel_type" in df.columns else "fuel"
    brand_col = "brand" if "brand" in df.columns else "company"

    # ---- 1. Price distribution (histogram buckets in ₹ lakh) ----
    bins   = [0, 200_000, 400_000, 600_000, 1_000_000, 1_500_000, 2_500_000, 5_000_000, 100_000_000]
    labels = ["0-2L", "2-4L", "4-6L", "6-10L", "10-15L", "15-25L", "25-50L", "50L+"]
    if "selling_price" in df.columns:
        df["price_band"] = pd.cut(df["selling_price"], bins=bins, labels=labels, right=False)
        price_dist = (
            df["price_band"]
            .value_counts()
            .reindex(labels, fill_value=0)
            .reset_index()
            .rename(columns={"price_band": "range", "count": "count"})
        )
        price_distribution = price_dist.to_dict(orient="records")
    else:
        price_distribution = []

    # ---- 2. Fuel type count ----
    if fuel_col in df.columns:
        fuel_counts = (
            df[fuel_col]
            .value_counts()
            .reset_index()
            .rename(columns={fuel_col: "name", "count": "value"})
        )
        fuel_type_count = fuel_counts.to_dict(orient="records")
    else:
        fuel_type_count = []

    # ---- 3. Average price by company/brand ----
    if brand_col in df.columns and "selling_price" in df.columns:
        brand_avg = (
            df.groupby(brand_col)["selling_price"]
            .mean()
            .round(0)
            .reset_index()
            .rename(columns={brand_col: "company", "selling_price": "avg_price"})
            .sort_values("avg_price", ascending=False)
        )
        brand_avg["avg_price_lakh"] = (brand_avg["avg_price"] / 100_000).round(2)
        avg_price_by_company = brand_avg.to_dict(orient="records")
    else:
        avg_price_by_company = []

    # ---- 4. Average price by year ----
    if "year" in df.columns and "selling_price" in df.columns:
        year_trend = (
            df.groupby("year")["selling_price"]
            .mean()
            .round(0)
            .reset_index()
            .rename(columns={"selling_price": "avg_price"})
            .sort_values("year")
        )
        year_trend["avg_price_lakh"] = (year_trend["avg_price"] / 100_000).round(2)
        price_trend_by_year = year_trend.to_dict(orient="records")
    else:
        price_trend_by_year = []

    # ---- 5. KM driven vs price (sample up to 500 rows to keep payload small) ----
    if "km_driven" in df.columns and "selling_price" in df.columns:
        sample = df[["km_driven", "selling_price"]].dropna().head(500)
        km_vs_price = [
            {
                "km":    round(float(r["km_driven"]) / 1000, 1),  # in thousands
                "price": round(float(r["selling_price"]) / 100_000, 2),  # in lakh
            }
            for _, r in sample.iterrows()
        ]
    else:
        km_vs_price = []

    # ---- 6. Summary stats ----
    summary = {}
    if "selling_price" in df.columns:
        summary["total_records"]     = int(len(df))
        summary["avg_price"]         = round(float(df["selling_price"].mean()), 2)
        summary["avg_price_lakh"]    = round(float(df["selling_price"].mean()) / 100_000, 2)
        summary["min_price"]         = round(float(df["selling_price"].min()), 2)
        summary["max_price"]         = round(float(df["selling_price"].max()), 2)
        summary["median_price"]      = round(float(df["selling_price"].median()), 2)
    if brand_col in df.columns:
        summary["total_brands"]      = int(df[brand_col].nunique())

    return {
        "summary":             summary,
        "price_distribution":  price_distribution,
        "fuel_type_count":     fuel_type_count,
        "avg_price_by_company": avg_price_by_company,
        "price_trend_by_year":  price_trend_by_year,
        "km_vs_price":         km_vs_price,
    }


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health", summary="Health check")
def health():
    return {
        "status": "ok",
        "model":  type(MODEL).__name__,
        "features": len(TRAINING_COLUMNS),
        "dataset_loaded": DF is not None,
    }


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _safe_float(v) -> Optional[float]:
    try:
        x = float(v)
        return None if math.isnan(x) else round(x, 4)
    except (TypeError, ValueError):
        return None


def _safe_int(v) -> Optional[int]:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Local development entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
