# budget_forecasting.py
# Install dependencies:
# pip install fastapi uvicorn chronos-forecasting pandas pyarrow

import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from chronos import Chronos2Pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model state
forecast_pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global forecast_pipeline
    logger.info("Loading Chronos-2 model...")
    forecast_pipeline = Chronos2Pipeline.from_pretrained(
        "amazon/chronos-2",
        device_map="cuda",
    )
    logger.info("Chronos-2 model loaded and ready.")
    yield
    logger.info("Shutting down forecast service.")


app = FastAPI(title="SnapReceipt Budget Forecast", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================
# REQUEST MODEL
# ==============================================================

class ReceiptEntry(BaseModel):
    date: Optional[str] = None
    created_at: Optional[str] = None
    total_amount: Optional[float] = None


class ForecastRequest(BaseModel):
    receipts: list[ReceiptEntry]
    budget: float = 2000.0


# ==============================================================
# CORE LOGIC
# ==============================================================

def parse_receipts(receipts: list[ReceiptEntry]):
    """
    Convert frontend receipt objects into (dates, amounts) lists.
    Uses 'date' if available, falls back to 'created_at'.
    Aggregates multiple receipts on the same day into one total.
    """
    daily_totals: dict[str, float] = {}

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

    dates = []
    amounts = []
    for day_key in sorted(daily_totals.keys()):
        dates.append(datetime.strptime(day_key, "%Y-%m-%d"))
        amounts.append(round(daily_totals[day_key], 2))

    return dates, amounts


def build_forecast(daily_amounts: list[float], dates: list[datetime], budget: float):
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)

    # --- Determine forecast horizon ---
    if today.month == 12:
        last_of_month = today.replace(year=today.year + 1, month=1, day=1) - timedelta(days=1)
    else:
        last_of_month = today.replace(month=today.month + 1, day=1) - timedelta(days=1)

    days_left = max((last_of_month - today).days, 1)

    # --- Build context DataFrame for Chronos-2 ---
    # Receipts are sparse (only days with spending), but Chronos-2 needs a
    # regular frequency to forecast. Reindex to a continuous daily range and
    # fill the gaps (days with no spending) with 0 so it can infer "D" freq.
    series = pd.Series(daily_amounts, index=pd.to_datetime(dates)).sort_index()
    full_range = pd.date_range(start=series.index.min(), end=series.index.max(), freq="D")
    series = series.reindex(full_range, fill_value=0.0)

    context_df = pd.DataFrame({
        "id": "user",
        "timestamp": series.index,
        "target": series.values,
    })

    # --- Run forecast ---
    pred_df = forecast_pipeline.predict_df(
        context_df,
        prediction_length=days_left,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column="id",
        timestamp_column="timestamp",
        target="target",
    )

    forecast_low = np.maximum(pred_df["0.1"].values, 0)
    forecast_mid = np.maximum(pred_df["0.5"].values, 0)
    forecast_high = np.maximum(pred_df["0.9"].values, 0)

    # --- Build cumulative actual spending for this month ---
    first_of_month = today.replace(day=1)

    month_totals = {}
    for d, a in zip(dates, daily_amounts):
        if d >= first_of_month:
            month_totals[d.day] = month_totals.get(d.day, 0) + a

    cumulative = 0.0
    actual_points = []
    for day_num in sorted(month_totals.keys()):
        cumulative += month_totals[day_num]
        actual_points.append({"day": day_num, "amount": round(cumulative, 2)})

    spent_so_far = cumulative

    # --- Build chart_data matching BudgetForecastCard shape ---
    chart_data = []

    for pt in actual_points:
        chart_data.append({
            "day": pt["day"],
            "actual": pt["amount"],
            "forecast": None,
        })

    if actual_points:
        chart_data[-1]["forecast"] = actual_points[-1]["amount"]

    running = spent_so_far
    forecast_days_detail = []
    for i in range(days_left):
        forecast_date = today + timedelta(days=i + 1)
        running += float(forecast_mid[i])
        chart_data.append({
            "day": forecast_date.day,
            "actual": None,
            "forecast": round(running, 2),
        })
        forecast_days_detail.append({
            "date": forecast_date.strftime("%Y-%m-%d"),
            "day": forecast_date.day,
            "low": round(float(forecast_low[i]), 2),
            "median": round(float(forecast_mid[i]), 2),
            "high": round(float(forecast_high[i]), 2),
        })

    # --- Totals ---
    projected_total = round(spent_so_far + float(forecast_mid.sum()), 2)
    projected_low = round(spent_so_far + float(forecast_low.sum()), 2)
    projected_high = round(spent_so_far + float(forecast_high.sum()), 2)
    remaining = round(budget - projected_total, 2)

    headroom = budget - projected_total
    if headroom > budget * 0.10:
        status = "ON_TRACK"
    elif headroom > 0:
        status = "AT_RISK"
    else:
        status = "OVER_BUDGET"

    return {
        "chart_data": chart_data,
        "forecast_days": forecast_days_detail,
        "summary": {
            "spent_so_far": round(spent_so_far, 2),
            "projected_total": projected_total,
            "projected_low": projected_low,
            "projected_high": projected_high,
            "budget": budget,
            "remaining": remaining,
            "status": status,
            "days_forecast": days_left,
            "days_history": len(daily_amounts),
        },
    }


# ==============================================================
# ENDPOINTS
# ==============================================================

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "amazon/chronos-2",
        "ready": forecast_pipeline is not None,
    }


@app.post("/forecast")
async def forecast(req: ForecastRequest):
    """
    Frontend sends its already-loaded receipts + budget.

    POST body:
    {
        "budget": 3000,
        "receipts": [
            {"date": "2026-04-01", "total_amount": 45.20},
            {"date": null, "created_at": "2026-04-02T10:00:00Z", "total_amount": 112.50}
        ]
    }
    """
    if forecast_pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    if not req.receipts:
        raise HTTPException(status_code=400, detail="No receipt data provided.")

    dates, amounts = parse_receipts(req.receipts)

    if len(dates) < 3:
        raise HTTPException(
            status_code=400,
            detail=f"Need at least 3 days of data for forecasting, got {len(dates)}.",
        )

    logger.info(f"Forecasting from {len(dates)} days of data, budget={req.budget}")

    try:
        result = build_forecast(amounts, dates, req.budget)
    except Exception as e:
        logger.error(f"Forecast failed: {e}")
        raise HTTPException(status_code=500, detail="Forecast generation failed.")

    return result


# Run with: uvicorn budget_forecasting:app --host 0.0.0.0 --port 8001