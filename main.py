import re
import json
import torch
import logging
from PIL import Image
from transformers import DonutProcessor, VisionEncoderDecoderModel, pipeline
from datetime import date

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress noisy logs from HuggingFace internals
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2")
model = VisionEncoderDecoderModel.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2")
model.to(device)
model.eval()

logger.info("Loading classifier model...")
classifier = pipeline(
    "zero-shot-classification",
    model="MoritzLaurer/deberta-v3-large-zeroshot-v2.0",
    device=0 if torch.cuda.is_available() else -1
)
logger.info("Classifier loaded.")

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


def classify_receipt(merchant_name: str, items: list) -> dict:
    item_names = ", ".join([i["description"] for i in items[:6]])
    text = f"Store: {merchant_name}. Items purchased: {item_names}."

    result = classifier(
        text,
        CATEGORIES,
        hypothesis_template="This is a purchase from the {} category.",
        multi_label=False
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
        ]
    }

image = Image.open("./output/images/receipt_0017.png").convert("RGB")
pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)

task_prompt = "<s_cord-v2>"
decoder_input_ids = processor.tokenizer(
    task_prompt,
    add_special_tokens=False,
    return_tensors="pt"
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


def parse_price(value):
    """Safely parse a price string like '8.00 A' or '14.40' into a float."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        # Strip trailing letters and symbols like 'A', '='
        cleaned = re.sub(r"[^\d.]", "", value)
        try:
            return float(cleaned)
        except ValueError:
            return 0.0
    return 0.0


def extract_items(menu):
    """Flatten the menu list into clean line items."""
    items = []
    if not isinstance(menu, list):
        return items

    for entry in menu:
        if not isinstance(entry, dict):
            continue

        name = entry.get("nm", "Unknown item")
        price = parse_price(entry.get("price"))

        # Parse count - default to 1
        cnt_raw = entry.get("cnt", "1")
        cnt_str = re.sub(r"[^\d]", "", str(cnt_raw))
        quantity = int(cnt_str) if cnt_str else 1

        # Some entries nest sub-items inside unitprice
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
                        "price": sub_price
                    })
            # Skip adding the parent entry since its price wraps the sub-items
            continue

        if name and price > 0:
            items.append({
                "description": name,
                "quantity": quantity,
                "price": price
            })

    return items


def map_to_structured(raw):
    """Map Donut output to the same structure as the Supabase edge function."""
    menu = raw.get("menu", [])
    # Donut sometimes returns menu as a dict instead of a list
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

    # Infer merchant name from first menu entry if available
    merchant_name = "Unknown"
    if menu and isinstance(menu[0], dict) and menu[0].get("nm"):
        merchant_name = menu[0]["nm"]

    classification = classify_receipt(merchant_name, items)

    structured = {
        "merchant_name": merchant_name,
        "date": str(date.today()),   # Donut doesn't always extract date reliably
        "total_amount": total_amount,
        "tax": tax,
        "category": classification["category"],
        "classification": classification,
        "items": items
    }

    return structured


result = map_to_structured(raw)
print(json.dumps(result, indent=2))

# Optionally save to a JSON file
with open("receipt_output.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)

print("\nSaved to receipt_output.json")