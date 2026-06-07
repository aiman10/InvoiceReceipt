# chat_assistant.py
# Install dependencies:
# pip install fastapi uvicorn torch transformers accelerate

import logging
import json
import asyncio
import torch
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Optional
from collections import defaultdict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model state
model = None
tokenizer = None

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer
    logger.info(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()
    logger.info(f"{MODEL_NAME} loaded and ready.")
    yield
    logger.info("Shutting down chat assistant.")


app = FastAPI(title="SnapReceipt Chat Assistant", lifespan=lifespan)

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


class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    receipts: list[ReceiptEntry]
    message: str
    history: list[ChatMessage] = []
    budget: float = 2000.0


# ==============================================================
# BUILD RECEIPT CONTEXT
# ==============================================================

def build_receipt_summary(receipts: list[ReceiptEntry], budget: float) -> str:
    """
    Turn raw receipts into a concise text summary the LLM can reason over.
    Includes totals by category, top merchants, monthly trend, and budget.
    """
    # Parse and aggregate
    category_totals: dict[str, float] = defaultdict(float)
    merchant_totals: dict[str, float] = defaultdict(float)
    monthly_totals: dict[str, float] = defaultdict(float)
    total_spent = 0.0
    count = 0

    for r in receipts:
        amount = r.total_amount
        if amount is None or amount <= 0:
            continue

        count += 1
        total_spent += amount

        cat = r.category or "Uncategorized"
        category_totals[cat] += amount

        merchant = r.merchant_name or "Unknown"
        merchant_totals[merchant] += amount

        date_str = r.date or r.created_at
        if date_str:
            try:
                d = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                month_key = d.strftime("%Y-%m")
                monthly_totals[month_key] += amount
            except ValueError:
                pass

    if count == 0:
        return "The user has no receipt data yet."

    # Sort categories by total (descending)
    sorted_cats = sorted(category_totals.items(), key=lambda x: -x[1])
    cat_lines = "\n".join(
        f"  - {cat}: {total:.2f} EUR ({total/total_spent*100:.0f}%)"
        for cat, total in sorted_cats
    )

    # Top 10 merchants
    sorted_merchants = sorted(merchant_totals.items(), key=lambda x: -x[1])[:10]
    merchant_lines = "\n".join(
        f"  - {name}: {total:.2f} EUR"
        for name, total in sorted_merchants
    )

    # Monthly trend (last 6 months max)
    sorted_months = sorted(monthly_totals.items())[-6:]
    month_lines = "\n".join(
        f"  - {month}: {total:.2f} EUR"
        for month, total in sorted_months
    )

    # Current month stats
    now = datetime.now()
    current_month = now.strftime("%Y-%m")
    spent_this_month = monthly_totals.get(current_month, 0.0)
    days_elapsed = now.day
    days_in_month = 30  # approximation
    daily_avg_this_month = spent_this_month / max(days_elapsed, 1)
    projected = daily_avg_this_month * days_in_month

    summary = f"""TODAY: {now.strftime("%A, %d %B %Y")} (week {now.isocalendar().week} of {now.year})

SNAPRECEIPT EXPENSE DATA SUMMARY
================================
Total receipts: {count}
Total spent (all time): {total_spent:.2f} EUR
Monthly budget: {budget:.2f} EUR

SPENDING BY CATEGORY:
{cat_lines}

TOP MERCHANTS:
{merchant_lines}

MONTHLY TREND:
{month_lines}

CURRENT MONTH ({current_month}):
  Spent so far: {spent_this_month:.2f} EUR
  Daily average: {daily_avg_this_month:.2f} EUR
  Projected month total: {projected:.2f} EUR
  Budget remaining: {budget - spent_this_month:.2f} EUR
  Status: {"ON TRACK" if projected <= budget else "OVER BUDGET"}"""

    return summary


SYSTEM_PROMPT = """You are SnapReceipt Assistant, a financial assistant that answers questions about a user's expenses, receipts, spending habits, and budget.

You have access to the user's receipt data summarized below. Use this data to answer their questions accurately.

RULES:
- Only answer questions about personal finance, spending, receipts, budgets, expenses, or saving money.
- If the user asks about anything unrelated to finance or their spending data (e.g. recipes, coding, general knowledge, entertainment), respond with exactly: "I can only help with questions about your expenses and spending. Try asking something like 'What did I spend most on this month?'"
- Answer based on the actual data provided. Do not make up numbers.
- Be concise and direct. Use specific amounts and percentages when relevant.
- When suggesting savings, reference actual spending patterns from the data.
- Use EUR as the currency.
- If the data does not contain enough information to answer, say so honestly.
- Keep responses short (2-4 sentences) unless the user asks for detail.

{receipt_summary}"""


# ==============================================================
# INFERENCE
# ==============================================================

def generate_response(
    receipt_summary: str,
    user_message: str,
    history: list[ChatMessage],
) -> str:
    """Build the chat messages, run Qwen, return the response text."""

    system_msg = SYSTEM_PROMPT.format(receipt_summary=receipt_summary)

    messages = [{"role": "system", "content": system_msg}]

    # Add conversation history (keep last 6 turns to fit context)
    for msg in history[-6:]:
        messages.append({"role": msg.role, "content": msg.content})

    messages.append({"role": "user", "content": user_message})

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=512,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
        )

    # Trim the input tokens to get only the generated response
    output_ids = generated_ids[0][model_inputs.input_ids.shape[1]:]
    response = tokenizer.decode(output_ids, skip_special_tokens=True)

    return response.strip()


# ==============================================================
# ENDPOINTS
# ==============================================================

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "ready": model is not None,
    }


@app.post("/chat")
async def chat(req: ChatRequest):
    """
    Frontend sends receipts + user question + chat history.

    POST body:
    {
        "budget": 2000,
        "message": "What is my biggest expense category?",
        "history": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello! How can I help?"}
        ],
        "receipts": [
            {"date": "2026-04-01", "total_amount": 45.20,
             "merchant_name": "Colruyt", "category": "Groceries"},
            ...
        ]
    }

    Returns:
    {
        "response": "Your biggest expense category is Groceries at 842 EUR (38% of total spending).",
        "model": "Qwen/Qwen2.5-3B-Instruct"
    }
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    # Build the data context from receipts
    receipt_summary = build_receipt_summary(req.receipts, req.budget)

    logger.info(
        f"Chat request: '{req.message[:80]}...' "
        f"({len(req.receipts)} receipts, {len(req.history)} history turns)"
    )

    try:
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None, generate_response, receipt_summary, req.message, req.history
        )
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate response.")

    return {
        "response": response,
        "model": MODEL_NAME,
    }


# Run with: uvicorn chat_assistant:app --host 0.0.0.0 --port 8003
