# server.py
# Install dependencies:
# pip install fastapi uvicorn pillow torch transformers sentencepiece python-multipart

import re
import json
import torch
import logging
from datetime import date
from contextlib import asynccontextmanager
from PIL import Image
from io import BytesIO

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from transformers import DonutProcessor, VisionEncoderDecoderModel, pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress noisy logs from HuggingFace internals
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)

# Global model state
model = None
processor = None
device = None
classifier = None

CATEGORIES = [
    # Food & Drink
    "Groceries",
    "Dining",
    "Fuel",
    # Shopping
    "Shopping",
    "Clothing",
    "Electronics",
    "Home & Garden",
    "Pet Care",
    # Leisure
    "Entertainment",
    "Subscriptions",
    "Hobbies & Sports",
    # Travel
    "Travel",
    "Accommodation",
    # Work & Finance
    "Office Supplies",
    "Business Meals",
    "Education",
    "Insurance",
    "Healthcare",
    # Utilities & Other
    "Utilities",
    "Office",
    "Gifts & Donations",
    "Taxes & Fees",
    "Other",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model on startup
    global model, processor, device
    logger.info("Loading Donut model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2")
    model = VisionEncoderDecoderModel.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2")
    model.to(device)
    model.eval()
    logger.info("Model loaded and ready.")

    global classifier
    logger.info("Loading classifier model...")
    classifier = pipeline(
        "zero-shot-classification",
        model="MoritzLaurer/deberta-v3-large-zeroshot-v2.0",
        device=0 if torch.cuda.is_available() else -1,
    )
    logger.info("Classifier loaded.")
    yield
    # Cleanup on shutdown
    logger.info("Shutting down.")


app = FastAPI(title="Receipt Extractor", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict to your frontend domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def classify_receipt(merchant_name: str, items: list) -> dict:
    item_names = ", ".join([i["description"] for i in items[:6]])
    text = f"Store: {merchant_name}. Items purchased: {item_names}."

    result = classifier(
        text,
        CATEGORIES,
        hypothesis_template="This is a purchase from the {} category.",
        multi_label=False,
    )

    top_label = result["labels"][0]
    top_score = result["scores"][0]
    logger.info(f"Classified as '{top_label}' with confidence {top_score:.2f}")

    return {
        "category": top_label,
        "confidence": round(top_score, 4),
        "model": "MoritzLaurer/deberta-v3-large-zeroshot-v2.0",
        "input_text": text,
        "all_scores": [
            {"label": label, "score": round(score, 4)}
            for label, score in zip(result["labels"], result["scores"])
        ],
    }


def parse_price(value) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = re.sub(r"[^\d.]", "", value)
        try:
            return float(cleaned)
        except ValueError:
            return 0.0
    return 0.0


def extract_items(menu: list) -> list:
    items = []
    if not isinstance(menu, list):
        return items

    for entry in menu:
        if not isinstance(entry, dict):
            continue

        name = entry.get("nm", "Unknown item")
        price = parse_price(entry.get("price"))
        cnt_raw = entry.get("cnt", "1")
        cnt_str = re.sub(r"[^\d]", "", str(cnt_raw))
        quantity = int(cnt_str) if cnt_str else 1

        unitprice_val = entry.get("unitprice")
        if isinstance(unitprice_val, list):
            for sub in unitprice_val:
                if isinstance(sub, dict) and sub.get("nm"):
                    sub_price = parse_price(sub.get("price"))
                    sub_cnt_str = re.sub(r"[^\d]", "", str(sub.get("cnt", "1")))
                    sub_qty = int(sub_cnt_str) if sub_cnt_str else 1
                    items.append({
                        "description": sub["nm"],
                        "quantity": sub_qty,
                        "price": sub_price,
                    })
            continue

        if name and price > 0:
            items.append({
                "description": name,
                "quantity": quantity,
                "price": price,
            })

    return items


def map_to_structured(raw: dict) -> dict:
    menu = raw.get("menu", [])
    if isinstance(menu, dict):
        menu = [menu]
    elif not isinstance(menu, list):
        menu = []

    sub_total = raw.get("sub_total", {})
    if not isinstance(sub_total, dict):
        sub_total = {}
    total = raw.get("total", {})
    if not isinstance(total, dict):
        total = {}

    items = extract_items(menu)
    total_amount = parse_price(total.get("total_price") or sub_total.get("subtotal_price"))
    tax = parse_price(sub_total.get("tax_price") or sub_total.get("etc"))

    merchant_name = "Unknown"
    if menu and isinstance(menu[0], dict) and menu[0].get("nm"):
        merchant_name = menu[0]["nm"]

    classification = classify_receipt(merchant_name, items)

    return {
        "merchant_name": merchant_name,
        "date": str(date.today()),
        "total_amount": total_amount,
        "tax": tax,
        "category": classification["category"],
        "classification": classification,
        "items": items,
    }


def run_inference(image: Image.Image) -> dict:
    pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)

    task_prompt = "<s_cord-v2>"
    decoder_input_ids = processor.tokenizer(
        task_prompt,
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids.to(device)

    with torch.no_grad():
        outputs = model.generate(
            pixel_values,
            decoder_input_ids=decoder_input_ids,
            max_length=model.decoder.config.max_position_embeddings,
            early_stopping=True,
            pad_token_id=processor.tokenizer.pad_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
            use_cache=True,
            num_beams=1,
            bad_words_ids=[[processor.tokenizer.unk_token_id]],
            return_dict_in_generate=True,
        )

    decoded = processor.batch_decode(outputs.sequences)[0]
    decoded = decoded.replace(processor.tokenizer.eos_token, "").replace(processor.tokenizer.pad_token, "")
    decoded = re.sub(r"<.*?>", "", decoded, count=1).strip()
    raw = processor.token2json(decoded)
    return map_to_structured(raw)


@app.get("/health")
def health():
    return {"status": "ok", "device": str(device)}


@app.post("/extract")
async def extract_receipt(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not open image file.")

    try:
        result = run_inference(image)
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        raise HTTPException(status_code=500, detail="Model inference failed.")

    return result