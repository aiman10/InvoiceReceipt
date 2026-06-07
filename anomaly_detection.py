# anomaly_detection.py
# Install dependencies:
# pip install fastapi uvicorn momentfm torch numpy

import logging
import numpy as np
import torch
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from momentfm import MOMENTPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# MOMENT expects fixed-length input windows of 512 timesteps
WINDOW_SIZE = 512

# Global model state
moment_model = None
device = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global moment_model, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    logger.info("Loading MOMENT-1-large in reconstruction mode...")
    moment_model = MOMENTPipeline.from_pretrained(
        "AutonLab/MOMENT-1-large",
        model_kwargs={"task_name": "reconstruction"},
    )
    moment_model.init()
    moment_model.to(device)
    moment_model.eval()
    logger.info("MOMENT model loaded and ready.")
    yield
    logger.info("Shutting down anomaly detection service.")


app = FastAPI(title="SnapReceipt Anomaly Detection", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================
# REQUEST / RESPONSE MODELS
# ==============================================================

class ReceiptEntry(BaseModel):
    date: Optional[str] = None
    created_at: Optional[str] = None
    total_amount: Optional[float] = None
    merchant_name: Optional[str] = None
    category: Optional[str] = None


class AnomalyRequest(BaseModel):
    receipts: list[ReceiptEntry]
    sensitivity: float = 2.0  # std deviations above mean = anomaly


# ==============================================================
# CORE LOGIC
# ==============================================================

def parse_receipts(receipts: list[ReceiptEntry]):
    """
    Convert receipt objects into a daily expense time series.
    Aggregates multiple receipts on the same day.
    Returns (dates, amounts, receipt_map) where receipt_map
    links each day back to the original receipts.
    """
    from collections import defaultdict

    daily_totals: dict[str, float] = {}
    daily_receipts: dict[str, list[dict]] = defaultdict(list)

    for r in receipts:
        date_str = r.date or r.created_at
        if not date_str:
            continue

        try:
            d = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
            day_key = d.strftime("%Y-%m-%d")
        except ValueError:
            continue

        amount = r.total_amount
        if amount is None or amount <= 0:
            continue

        daily_totals[day_key] = daily_totals.get(day_key, 0) + amount
        daily_receipts[day_key].append({
            "date": day_key,
            "amount": amount,
            "merchant": r.merchant_name,
            "category": r.category,
        })

    dates = sorted(daily_totals.keys())
    amounts = [daily_totals[d] for d in dates]
    receipt_map = {d: daily_receipts[d] for d in dates}

    return dates, amounts, receipt_map


def pad_to_window(values: list[float]) -> np.ndarray:
    """
    MOMENT requires input length of exactly 512.
    If shorter, left-pad with the series mean.
    If longer, take the last 512 values.
    """
    arr = np.array(values, dtype=np.float32)

    if len(arr) >= WINDOW_SIZE:
        return arr[-WINDOW_SIZE:]

    # Left-pad with mean value
    pad_val = np.mean(arr)
    padded = np.full(WINDOW_SIZE, pad_val, dtype=np.float32)
    padded[-len(arr):] = arr
    return padded


def detect_anomalies(amounts: list[float], dates: list[str],
                     receipt_map: dict, sensitivity: float):
    """
    Run MOMENT reconstruction on the expense time series.
    Anomaly score = MSE between original and reconstructed values.
    Flag days where score > mean + (sensitivity * std).
    """
    n_original = len(amounts)

    # Pad/trim to 512 for MOMENT
    padded = pad_to_window(amounts)

    # Shape: (batch=1, channels=1, length=512)
    input_tensor = torch.tensor(padded).unsqueeze(0).unsqueeze(0).to(device)

    # Create input mask (1 = observed, 0 = missing)
    input_mask = torch.ones(1, WINDOW_SIZE).to(device)

    with torch.no_grad():
        output = moment_model(x_enc=input_tensor, input_mask=input_mask)

    # Reconstruction: shape (1, 1, 512)
    reconstructed = output.reconstruction.squeeze().cpu().numpy()
    original = padded

    # Per-timestep anomaly score (squared error)
    anomaly_scores_full = (original - reconstructed) ** 2

    # Only keep scores for the actual data (not padding)
    offset = WINDOW_SIZE - n_original
    anomaly_scores = anomaly_scores_full[offset:]

    # Threshold: mean + sensitivity * std
    mean_score = float(np.mean(anomaly_scores))
    std_score = float(np.std(anomaly_scores))
    threshold = mean_score + sensitivity * std_score

    # Build per-day results
    anomalies = []
    daily_details = []

    for i, (date, amount, score) in enumerate(
        zip(dates, amounts, anomaly_scores)
    ):
        is_anomaly = bool(score > threshold)
        detail = {
            "date": date,
            "amount": round(float(amount), 2),
            "anomaly_score": round(float(score), 4),
            "is_anomaly": is_anomaly,
        }
        daily_details.append(detail)

        if is_anomaly:
            # Include the original receipts for this day
            anomalies.append({
                "date": date,
                "daily_total": round(float(amount), 2),
                "anomaly_score": round(float(score), 4),
                "severity": round(float((score - mean_score) / std_score), 2)
                            if std_score > 0 else 0.0,
                "receipts": receipt_map.get(date, []),
            })

    return {
        "anomalies": anomalies,
        "daily_scores": daily_details,
        "stats": {
            "total_days": n_original,
            "anomalies_found": len(anomalies),
            "threshold": round(threshold, 4),
            "mean_score": round(mean_score, 4),
            "std_score": round(std_score, 4),
            "sensitivity": sensitivity,
        },
    }


# ==============================================================
# ENDPOINTS
# ==============================================================

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "AutonLab/MOMENT-1-large",
        "task": "anomaly_detection (reconstruction)",
        "ready": moment_model is not None,
    }


@app.post("/anomalies")
async def find_anomalies(req: AnomalyRequest):
    """
    Frontend sends receipts, gets back flagged anomalies.

    POST body:
    {
        "sensitivity": 2.0,
        "receipts": [
            {"date": "2026-04-01", "total_amount": 45.20,
             "merchant_name": "Colruyt", "category": "Groceries"},
            ...
        ]
    }

    Returns:
    - anomalies: list of flagged days with receipts
    - daily_scores: per-day anomaly scores for charting
    - stats: threshold, mean, std info
    """
    if moment_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    if not req.receipts:
        raise HTTPException(status_code=400, detail="No receipt data provided.")

    dates, amounts, receipt_map = parse_receipts(req.receipts)

    if len(dates) < 7:
        raise HTTPException(
            status_code=400,
            detail=f"Need at least 7 days of data, got {len(dates)}.",
        )

    logger.info(
        f"Running anomaly detection on {len(dates)} days, "
        f"sensitivity={req.sensitivity}"
    )

    try:
        result = detect_anomalies(amounts, dates, receipt_map, req.sensitivity)
    except Exception as e:
        logger.error(f"Anomaly detection failed: {e}")
        raise HTTPException(status_code=500, detail="Anomaly detection failed.")

    return result


# Run with: uvicorn anomaly_detection:app --host 0.0.0.0 --port 8002
