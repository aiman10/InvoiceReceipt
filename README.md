# SnapReceipt — Backend (AI Services)

This folder contains the Python AI backend for **SnapReceipt**. It is a set of
independent [FastAPI](https://fastapi.tiangolo.com/) microservices, each wrapping
a different machine-learning model. The React frontend (in the sibling
`quick-file-ai/` folder) calls these services over HTTP.

Each service loads its model once at startup and exposes a small JSON API.
Services are independent — run only the ones you need.

---

## Models used

| Purpose                  | Model                                                                 |
| ------------------------ | --------------------------------------------------------------------- |
| Image → text (OCR)       | [`naver-clova-ix/donut-base-finetuned-cord-v2`](https://huggingface.co/naver-clova-ix/donut-base-finetuned-cord-v2) |
| Category classification  | [`MoritzLaurer/deberta-v3-large-zeroshot-v2.0`](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v2.0) |
| Budget forecasting       | [`amazon/chronos-2`](https://huggingface.co/amazon/chronos-2)         |
| Anomaly detection        | [`AutonLab/MOMENT-1-large`](https://huggingface.co/AutonLab/MOMENT-1-large) |
| Chat assistant (LLM)     | [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) |

---

## Services overview

| File                     | Service                | Port | Endpoint    | Input                              |
| ------------------------ | ---------------------- | ---- | ----------- | ---------------------------------- |
| `server.py`              | Receipt Extractor      | 8080 | `POST /extract`   | Receipt image (multipart upload)   |
| `budget_forecasting.py`  | Budget Forecast        | 8001 | `POST /forecast`  | Receipts JSON + budget             |
| `anomaly_detection.py`   | Anomaly Detection      | 8002 | `POST /anomalies` | Receipts JSON + sensitivity        |
| `chat_assistant.py`      | Chat Assistant         | 8003 | `POST /chat`      | Receipts JSON + message + history  |

Every service also exposes `GET /health` (returns `{"status": "ok", "ready": true}`)
so you can confirm the model finished loading.

Supporting scripts (not servers):

| File                     | Purpose                                                                 |
| ------------------------ | ----------------------------------------------------------------------- |
| `main.py`                | Standalone script to run the Donut model on a single image (no server). |
| `generate_receipts.py`   | Generates synthetic receipts and uploads them to Supabase (test data).  |
| `train_donut_invoice (1).ipynb` | Notebook used to fine-tune the Donut model.                      |

---

## Prerequisites

- **Python 3.10+** (developed on 3.12)
- A **GPU is strongly recommended.** `budget_forecasting.py` requires CUDA
  (`device_map="cuda"`); the others fall back to CPU but will be slow.
- The first run of each service **downloads its model** from Hugging Face
  (hundreds of MB to several GB) and caches it under `~/.cache/huggingface`.

---

## Setup

Create and activate a virtual environment once, then install dependencies:

```powershell
# From this folder (InvoiceReceipt)
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # PowerShell
pip install -r requirements.txt
```

> If activation is blocked by execution policy, run once:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

For **CUDA acceleration**, install the matching PyTorch build *before*
`requirements.txt` — see https://pytorch.org/get-started/locally/. Example:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

`generate_receipts.py` additionally needs a `.env` file with your Supabase
service credentials (`SUPABASE_URL`, `SUPABASE_KEY`).

---

## Running the services

Each service runs in **its own terminal** (activate the venv in each). The port
numbers are not arbitrary — the frontend expects each service on the port below.

```powershell
# Receipt extractor (called by the Supabase extract-receipt edge function)
uvicorn server:app --host 0.0.0.0 --port 8080

# Budget forecasting
uvicorn budget_forecasting:app --host 0.0.0.0 --port 8001

# Anomaly detection
uvicorn anomaly_detection:app --host 0.0.0.0 --port 8002

# Chat assistant
uvicorn chat_assistant:app --host 0.0.0.0 --port 8003
```

Add `--reload` during development to auto-restart on file changes.

---

## API reference

All services allow CORS from any origin (dev convenience — restrict in production)
and accept/return JSON unless noted.

### Receipt Extractor — `POST /extract` (port 8080)

`multipart/form-data` with a single image `file`. Returns the extracted fields:

```json
{
  "merchant_name": "Colruyt",
  "date": "2026-06-07",
  "total_amount": 45.20,
  "tax": 3.10,
  "category": "Groceries",
  "classification": { "...": "confidence scores" },
  "items": [{ "description": "Milk", "quantity": 1, "price": 1.29 }]
}
```

> This service is invoked by the frontend's Supabase edge function
> `extract-receipt`, which posts the receipt image to `http://localhost:8080/extract`.

### Budget Forecast — `POST /forecast` (port 8001)

```json
{
  "budget": 3000,
  "receipts": [
    { "date": "2026-06-01", "total_amount": 45.20 },
    { "created_at": "2026-06-02T10:00:00Z", "total_amount": 112.50 }
  ]
}
```

Returns `chart_data`, per-day `forecast_days` (low/median/high quantiles), and a
`summary` (projected total, remaining budget, ON_TRACK / AT_RISK / OVER_BUDGET).
Needs at least 3 days of data. Sparse days are filled with 0 so Chronos-2 can
infer a daily frequency.

### Anomaly Detection — `POST /anomalies` (port 8002)

```json
{
  "sensitivity": 2.0,
  "receipts": [
    { "date": "2026-06-01", "total_amount": 45.20, "merchant_name": "Colruyt", "category": "Groceries" }
  ]
}
```

`sensitivity` is the number of standard deviations above the mean reconstruction
error that flags a day as anomalous. Returns flagged `anomalies`, `daily_scores`,
and `stats`.

### Chat Assistant — `POST /chat` (port 8003)

```json
{
  "budget": 3000,
  "message": "What is my biggest expense category?",
  "history": [
    { "role": "user", "content": "Hi" },
    { "role": "assistant", "content": "Hello! How can I help?" }
  ],
  "receipts": [
    { "date": "2026-06-01", "total_amount": 45.20, "merchant_name": "Colruyt", "category": "Groceries" }
  ]
}
```

Returns `{ "response": "...", "model": "Qwen/Qwen2.5-3B-Instruct" }`. The service
summarizes the receipts (totals by category/merchant/month + current date) and
injects that summary into the system prompt, replays the last 6 history turns,
and is instructed to only answer finance-related questions.

---

## How it fits together

```
                 React frontend (quick-file-ai, port 8000)
                          │
        ┌─────────────────┼──────────────────┬──────────────────┐
        │ (Supabase edge  │ fetch            │ fetch            │ fetch
        │  function)      ▼                  ▼                  ▼
   /extract:8080    /forecast:8001    /anomalies:8002      /chat:8003
   Donut + DeBERTa  Chronos-2         MOMENT               Qwen2.5-3B
```

The forecast, anomaly, and chat services are **stateless**: the frontend loads
the user's receipts from Supabase (scoped per user by row-level security) and
sends them in the request body. None of these services connect to a database
directly.

---

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `Could not infer frequency` (forecast) | Receipts too sparse — the service now fills missing days with 0; ensure ≥3 days of data. |
| `numpy.float32 is not iterable` (forecast) | Fixed — numeric values are cast to native floats before JSON serialization. |
| Frontend shows "couldn't reach assistant on 8003" but `/health` is OK | Generation is slow and was blocking the event loop; the `/chat` endpoint now runs inference in a thread executor. Restart the service. |
| CUDA out of memory | Close other GPU processes, or run fewer services at once. The chat model (3B) is the heaviest. |
| Model re-downloads every run | Check the `HF_HOME` / `~/.cache/huggingface` cache is writable. |
