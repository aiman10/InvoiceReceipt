# generate_receipts.py
# Generates synthetic Belgian-context receipt images with matching JSON ground truth.
#
# Usage:
#   python generate_receipts.py                 # generate 500 receipts (default)
#   python generate_receipts.py --count 100     # generate N receipts
#   python generate_receipts.py --seed 123      # override random seed
#   python generate_receipts.py --clean         # delete all generated output

import argparse
import json
import random
import os
import uuid
from supabase import create_client, Client
from dotenv import load_dotenv
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "output"
IMAGES_DIR = OUTPUT_DIR / "images"
LABELS_DIR = OUTPUT_DIR / "labels"
DATASET_FILE = OUTPUT_DIR / "dataset.jsonl"

FONT_CANDIDATES = [
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/cour.ttf",
    "C:/Windows/Fonts/lucon.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]

CANVAS_WIDTH = 400
CANVAS_MIN_HEIGHT = 700
CANVAS_MAX_HEIGHT = 900

# ─── GROCERY STORES ──────────────────────────────────────────────────────────

# (store_name, is_grocery_focused)
STORES = [
    ("ALBERT HEIJN", True),
    ("COLRUYT", True),
    ("DELHAIZE", True),
    ("CARREFOUR", True),
    ("ALDI", True),
    ("LIDL", True),
    ("SPAR", True),
    ("OKAY", True),
    ("PROXY DELHAIZE", True),
    ("INTERMARCHE", True),
    ("MATCH", True),
    ("LOUIS DELHAIZE", True),
    ("BIO-PLANET", True),
    ("CRU", True),
    ("CARREFOUR EXPRESS", True),
    ("ACTION", False),
    ("HEMA", False),
    ("KRUIDVAT", False),
    ("DI", False),
    ("BLOKKER", False),
    ("IKEA", False),
    ("MEDIA MARKT", False),
    ("DECATHLON", False),
    ("BRICO", False),
    ("GAMMA", False),
    ("A.S.ADVENTURE", False),
    ("JBC", False),
    ("ZEB", False),
    ("E5 MODE", False),
    ("TOM & CO", False),
    ("ANIMALIS", False),
]

STREETS = [
    "Rue de la Loi", "Meir", "Grote Markt", "Kapellestraat", "Nieuwstraat",
    "Avenue Louise", "Chaussee de Waterloo", "Lange Gasthuisstraat",
    "Korenmarkt", "Veldstraat", "Demerstraat", "Bondgenotenlaan",
    "Avenue de la Toison d'Or", "Bruul", "Kouter", "Hoogstraat",
    "Wapper", "Groenplaats", "Sint-Jansplein",
]

CITIES = [
    ("Brussel", "1000"), ("Antwerpen", "2000"), ("Gent", "9000"),
    ("Luik", "4000"), ("Brugge", "8000"), ("Hasselt", "3500"),
    ("Leuven", "3000"), ("Mechelen", "2800"), ("Namen", "5000"),
    ("Charleroi", "6000"), ("Oostende", "8400"), ("Kortrijk", "8500"),
    ("Turnhout", "2300"), ("Genk", "3600"),
]

# Each product: (name, vat_category, min_price, max_price)
# vat_category: "food" (6%), "restaurant" (12%), "other" (21%), "exempt" (0%)
GROCERIES = [
    ("Volle melk 1L", "food", 1.10, 1.60),
    ("Halfvolle melk 1L", "food", 1.05, 1.55),
    ("Brood bruin", "food", 1.80, 2.80),
    ("Brood wit", "food", 1.60, 2.50),
    ("Baguette", "food", 0.90, 1.80),
    ("Croissant", "food", 0.95, 1.60),
    ("Eieren 6st", "food", 1.95, 3.20),
    ("Eieren bio 10st", "food", 3.50, 4.80),
    ("Kaas jong", "food", 3.20, 5.40),
    ("Kaas brugge", "food", 4.50, 7.20),
    ("Bananen", "food", 1.40, 2.60),
    ("Tomaten kerstomaten", "food", 2.10, 3.80),
    ("Aardappelen 2kg", "food", 2.50, 4.20),
    ("Kipfilet", "food", 5.40, 9.20),
    ("Rijst basmati 1kg", "food", 2.20, 4.50),
    ("Pasta penne 500g", "food", 1.10, 2.30),
    ("Yoghurt natuur 1kg", "food", 1.60, 2.80),
    ("Boter 250g", "food", 2.20, 3.60),
    ("Appels jonagold", "food", 1.90, 3.40),
    ("Uien 1kg", "food", 1.20, 2.10),
    ("Komkommer", "food", 0.80, 1.60),
    ("Sla krop", "food", 1.10, 1.90),
    ("Champignons 250g", "food", 1.40, 2.60),
    ("Gehakt rund 500g", "food", 4.80, 7.50),
    ("Zalm filet", "food", 6.50, 11.80),
    ("Olijfolie 500ml", "food", 4.20, 8.90),
    ("Suiker 1kg", "food", 1.10, 1.80),
    ("Bloem patent 1kg", "food", 1.00, 1.60),
    ("Koffie bonen 500g", "food", 5.50, 9.80),
    ("Thee groen 20st", "food", 2.10, 3.60),
    ("Chocolademelk 1L", "food", 1.50, 2.40),
    ("Paprika rood", "food", 0.90, 1.80),
    ("Wortelen 1kg", "food", 1.10, 1.90),
    ("Courgette", "food", 1.20, 2.10),
    ("Ham gekookt 100g", "food", 1.80, 3.20),
]

HOUSEHOLD = [
    ("Toiletpapier 12r", "other", 5.40, 8.90),
    ("Afwasmiddel 1L", "other", 2.10, 3.80),
    ("Keukenrol 4st", "other", 3.20, 5.60),
    ("Vaatwas tabs 30st", "other", 5.90, 9.80),
    ("Wasmiddel 2L", "other", 7.50, 13.40),
    ("Allesreiniger", "other", 2.40, 4.20),
    ("Spons pack 6st", "other", 1.80, 3.20),
    ("Vuilzakken 30L", "other", 3.10, 5.40),
    ("WC-reiniger", "other", 2.20, 3.80),
    ("Wasverzachter", "other", 3.60, 6.20),
]

DRINKS_SNACKS = [
    ("Coca-Cola 1.5L", "food", 1.90, 2.80),
    ("Spa water 6x1L", "food", 2.40, 3.80),
    ("Jupiler 6-pack", "other", 5.90, 8.40),
    ("Duvel 33cl", "other", 2.10, 3.20),
    ("Stella Artois 6-pack", "other", 5.40, 7.90),
    ("Rode wijn", "other", 4.50, 12.80),
    ("Witte wijn", "other", 4.20, 11.50),
    ("Chips paprika 200g", "food", 1.80, 2.90),
    ("Pringles original", "food", 2.10, 3.40),
    ("M&M's 250g", "food", 2.80, 4.20),
    ("Snickers", "food", 0.90, 1.60),
    ("KitKat 4-pack", "food", 1.90, 3.20),
    ("Nuts mix 200g", "food", 2.40, 4.10),
    ("Ice Tea 1.5L", "food", 1.60, 2.60),
    ("Fanta 1.5L", "food", 1.70, 2.70),
]

OTHER = [
    ("Batterijen AA 4st", "other", 3.90, 6.80),
    ("Notitieboek A5", "other", 2.20, 4.50),
    ("Pen blauw", "other", 1.10, 2.30),
    ("Gloeilamp LED", "other", 3.40, 7.80),
    ("Hondenvoer 1kg", "other", 4.20, 7.90),
    ("Kattensnoep", "other", 1.90, 3.40),
    ("Shampoo 400ml", "other", 2.80, 6.40),
    ("Tandpasta", "other", 1.90, 4.20),
    ("Deodorant", "other", 2.50, 4.80),
]

CATEGORY_POOLS = {
    "groceries": GROCERIES,
    "household": HOUSEHOLD,
    "drinks_snacks": DRINKS_SNACKS,
    "other": OTHER,
}

# Weights when picking items for a grocery-focused store
GROCERY_STORE_WEIGHTS = [
    ("groceries", 0.70),
    ("drinks_snacks", 0.15),
    ("household", 0.10),
    ("other", 0.05),
]

# Weights for non-grocery stores — mostly other/household
OTHER_STORE_WEIGHTS = [
    ("other", 0.55),
    ("household", 0.25),
    ("drinks_snacks", 0.15),
    ("groceries", 0.05),
]

# ─── DINING ──────────────────────────────────────────────────────────────────

DINING_MERCHANTS = [
    "QUICK", "MC DONALD'S", "BURGER KING", "PIZZA HUT", "SUBWAY",
    "EXKI", "LE PAIN QUOTIDIEN", "BRASSERIE CENTRALE",
    "FRITUUR DE GOUDEN PATAT", "CAFE DES ARTISTES", "DE BRASSERIE",
    "PIZZERIA NAPOLI", "SUSHI HOUSE", "RESTAURANT CHEZ PIERRE",
    "THAI GARDEN", "CAFETARIA HET ANKER", "FRITERIE DU MIDI",
    "RISTORANTE ROMA", "TAVERNE LE VIEUX BRUXELLES", "BRASSERIE DU PARC",
]

# Belgian restaurant food: 12% VAT; alcohol: 21%
DINING_ITEMS = [
    ("Steak frites", "restaurant", 14.50, 24.00),
    ("Spaghetti bolognaise", "restaurant", 10.50, 16.00),
    ("Pizza Margherita", "restaurant", 10.00, 15.50),
    ("Pizza Quattro Stagioni", "restaurant", 12.00, 17.50),
    ("Salade Caesar", "restaurant", 9.50, 14.00),
    ("Croque-monsieur", "restaurant", 7.50, 11.00),
    ("Hamburger Classic", "restaurant", 8.50, 13.50),
    ("Hamburger BBQ", "restaurant", 9.50, 14.50),
    ("Kip curry", "restaurant", 11.00, 16.50),
    ("Zalm met groenten", "restaurant", 14.00, 22.00),
    ("Soep van de dag", "restaurant", 5.50, 8.50),
    ("Brood met beleg", "restaurant", 4.50, 7.50),
    ("Croissant + koffie", "restaurant", 4.50, 6.50),
    ("Pannenkoek + suiker", "restaurant", 5.50, 8.00),
    ("Wafel + slagroom", "restaurant", 5.00, 7.50),
    ("Coca-Cola 33cl", "restaurant", 2.80, 4.00),
    ("Spa water 33cl", "restaurant", 2.00, 3.50),
    ("Jupiler 25cl", "other", 2.50, 4.00),
    ("Huiswijn glas", "other", 3.50, 6.00),
    ("Koffie", "restaurant", 2.00, 3.50),
    ("Dessert du jour", "restaurant", 5.50, 8.50),
    ("Tiramisu", "restaurant", 5.00, 7.50),
    ("Moules-frites", "restaurant", 14.00, 22.00),
    ("Filet américain", "restaurant", 12.00, 18.00),
    ("Quiche lorraine", "restaurant", 8.50, 12.00),
    ("Friet groot + saus", "restaurant", 3.50, 5.50),
    ("Broodje kebab", "restaurant", 5.50, 8.00),
    ("Sushi set 8st", "restaurant", 12.00, 18.00),
    ("Pad thai", "restaurant", 11.00, 16.00),
    ("Carbonara", "restaurant", 11.00, 15.50),
]

# ─── FUEL ────────────────────────────────────────────────────────────────────

FUEL_MERCHANTS = [
    "Q8", "SHELL", "ESSO", "TOTAL", "TEXACO", "LUKOIL",
    "AVIA", "Q8 EASY", "TOTAL ACCESS", "STAR OIL",
]

# (fuel_name, min_liters, max_liters, min_price_per_liter, max_price_per_liter)
FUEL_TYPES = [
    ("Euro 95 E10", 20.0, 65.0, 1.499, 1.799),
    ("Diesel B7",   20.0, 70.0, 1.549, 1.899),
    ("Super 98",    20.0, 60.0, 1.649, 1.999),
    ("LPG",         10.0, 40.0, 0.499, 0.749),
]

FUEL_EXTRAS = [
    ("Carwash Basic", "other", 5.00, 8.00),
    ("Carwash Premium", "other", 9.00, 15.00),
    ("Ruitenwisservloeistof 1L", "other", 2.50, 4.50),
    ("Motorolie 5W-30 1L", "other", 8.50, 15.00),
    ("Energiedrank 250ml", "food", 1.80, 2.80),
    ("Koffie large", "food", 1.80, 2.80),
]

# ─── SUBSCRIPTIONS ───────────────────────────────────────────────────────────

SUBSCRIPTION_MERCHANTS = [
    "NETFLIX", "SPOTIFY", "DISNEY+", "APPLE", "MICROSOFT 365",
    "ADOBE", "AMAZON PRIME", "YOUTUBE PREMIUM", "CANAL+",
    "PROXIMUS PICKX", "DEEZER", "HBO MAX", "PARAMOUNT+", "VTMGO",
]

SUBSCRIPTION_ITEMS = [
    ("Netflix Standard - maandabonnement", "other", 13.99, 13.99),
    ("Netflix Premium - maandabonnement", "other", 17.99, 17.99),
    ("Netflix met reclame", "other", 5.99, 5.99),
    ("Spotify Premium", "other", 10.99, 10.99),
    ("Spotify Duo", "other", 14.99, 14.99),
    ("Spotify Family", "other", 17.99, 17.99),
    ("Disney+ Standard", "other", 8.99, 8.99),
    ("Disney+ Premium", "other", 11.99, 11.99),
    ("Apple TV+", "other", 8.99, 8.99),
    ("Apple Music", "other", 10.99, 10.99),
    ("Apple One Individual", "other", 19.95, 19.95),
    ("Microsoft 365 Personal", "other", 7.00, 7.00),
    ("Microsoft 365 Family", "other", 10.00, 10.00),
    ("Adobe Creative Cloud", "other", 54.99, 84.99),
    ("Amazon Prime", "other", 4.99, 4.99),
    ("YouTube Premium", "other", 13.99, 13.99),
    ("Canal+ Sport", "other", 19.99, 24.99),
    ("Proximus Pickx Plus", "other", 12.99, 24.99),
    ("Deezer Premium", "other", 10.99, 10.99),
    ("HBO Max Standard", "other", 9.99, 15.99),
]

# ─── INSURANCE ───────────────────────────────────────────────────────────────

INSURANCE_MERCHANTS = [
    "AXA BELGIUM", "AG INSURANCE", "ETHIAS", "KBC VERZEKERINGEN",
    "BELFIUS INSURANCE", "GENERALI BELGIUM", "ALLIANZ BELGIQUE",
    "P&V VERZEKERINGEN", "DVV VERZEKERINGEN", "VIVIUM",
]

# Insurance is exempt from Belgian VAT (special insurance taxes apply instead)
INSURANCE_ITEMS = [
    ("Autoverzekering BA - maandpremie", "exempt", 45.00, 120.00),
    ("Autoverzekering omnium - maandpremie", "exempt", 80.00, 200.00),
    ("Brandverzekering - maandpremie", "exempt", 25.00, 75.00),
    ("Familiale verzekering - maandpremie", "exempt", 12.00, 35.00),
    ("Hospitalisatieverzekering - maandpremie", "exempt", 35.00, 95.00),
    ("Reisverzekering - jaarpremie", "exempt", 49.00, 149.00),
    ("Rechtsbijstand - kwartaalpremie", "exempt", 35.00, 85.00),
    ("Levensverzekering - maandpremie", "exempt", 80.00, 250.00),
    ("Invaliditeitsverzekering - maandpremie", "exempt", 45.00, 120.00),
    ("Fietsverzekering - jaarpremie", "exempt", 25.00, 60.00),
]

# ─── HEALTHCARE ──────────────────────────────────────────────────────────────

HEALTHCARE_MERCHANTS = [
    "PHARMACIE CENTRALE", "APOTHEEK DE LINDE", "PHARMACIE BRUYNEEL",
    "APOTHEEK CENTRUM", "PHARMACIE DE LA PLACE", "APOTHEEK NIJS",
    "PHARMACIE DUPONT", "APOTHEEK VAN DE BERG", "PHARMA SANTE",
    "APOTHEEK DE STER",
]

# Medical consultations: exempt; medicines: 6% (food category)
HEALTHCARE_ITEMS = [
    ("Raadpleging huisarts", "exempt", 22.00, 28.00),
    ("Raadpleging specialist", "exempt", 35.00, 65.00),
    ("Tandartsbezoek controle", "exempt", 30.00, 45.00),
    ("Tandartsbezoek vulling", "exempt", 45.00, 90.00),
    ("Kinesitherapie sessie", "exempt", 25.00, 40.00),
    ("Bloedafname labo", "exempt", 12.00, 25.00),
    ("Paracetamol 1g 30st", "food", 3.50, 5.20),
    ("Ibuprofen 400mg 30st", "food", 5.50, 8.90),
    ("Aspirine 500mg 20st", "food", 3.20, 4.80),
    ("Nurofen Express 200mg", "food", 6.50, 9.80),
    ("Vitamine C 1000mg 60st", "food", 8.50, 14.00),
    ("Omega-3 90 capsules", "food", 12.00, 22.00),
    ("Hoestsiroop 200ml", "food", 7.50, 12.00),
    ("Neusdruppels saline", "food", 5.50, 9.00),
    ("Zonnebrand SPF50 200ml", "food", 9.50, 16.00),
    ("Wondpleister 20st", "food", 4.50, 7.50),
]

# ─── OFFICE ──────────────────────────────────────────────────────────────────

OFFICE_MERCHANTS = [
    "STAPLES", "OFFICE DEPOT", "LYRECO", "VIKING", "CALIPAGE",
    "BURO MARKET", "OFFICEWORLD", "BUREAU DIRECT", "PARO OFFICE",
    "INAPA BELGIUM",
]

OFFICE_ITEMS = [
    ("A4 papier 500 vel", "other", 4.50, 8.90),
    ("A4 papier 80g 5 riemen", "other", 18.00, 32.00),
    ("Balpen blauw 10st", "other", 3.50, 7.00),
    ("Balpen zwart 10st", "other", 3.50, 7.00),
    ("Potlood HB 12st", "other", 2.80, 5.50),
    ("Marker permanent zwart", "other", 2.20, 4.50),
    ("Post-it 100v geel", "other", 2.50, 4.80),
    ("Ringmap A4 blauw", "other", 2.80, 5.50),
    ("Ordner 75mm blauw", "other", 4.50, 8.50),
    ("Schaar 21cm", "other", 3.50, 7.50),
    ("Tape 19mm 33m", "other", 2.50, 4.80),
    ("Niettang + 1000 nieten", "other", 8.50, 16.00),
    ("Enveloppen C5 50st", "other", 5.50, 9.80),
    ("Laserprinter toner black", "other", 45.00, 95.00),
    ("Inktcartridge kleur", "other", 22.00, 45.00),
    ("USB-stick 32GB", "other", 8.50, 18.00),
    ("Whiteboard marker 4st", "other", 4.50, 8.50),
    ("Documentenmap 10st", "other", 3.50, 6.50),
    ("Rekenmachine", "other", 8.50, 22.00),
    ("Bureauklok", "other", 12.00, 28.00),
]

# ─── TRAVEL ──────────────────────────────────────────────────────────────────

TRAVEL_MERCHANTS = [
    "NMBS / SNCB", "DE LIJN", "TEC", "STIB / MIVB", "THALYS",
    "EUROSTAR", "IBIS HOTELS", "NOVOTEL", "NH HOTELS",
    "MARRIOTT BRUSSELS", "HILTON BRUSSELS", "FLIXBUS",
    "BRUSSELS AIRLINES", "Q-PARK", "BLUE-BIKE",
]

# Passenger transport: 6% (food category); hotels/parking: 21% (other); restaurant in hotel: 12%
TRAVEL_ITEMS = [
    ("Treinticket 2e kl Brussel-Gent v/r", "food", 12.00, 18.00),
    ("Treinticket 2e kl Brussel-Antwerpen v/r", "food", 14.00, 20.00),
    ("Treinticket 2e kl Brussel-Luik v/r", "food", 16.00, 24.00),
    ("Maandabonnement trein 2e kl", "food", 85.00, 200.00),
    ("Thalys Brussel-Parijs 2e kl", "food", 45.00, 120.00),
    ("Eurostar Brussel-Londen 2e kl", "food", 55.00, 180.00),
    ("Busticket dagpas", "food", 7.50, 12.00),
    ("Metro dagticket", "food", 3.50, 5.50),
    ("Hotelkamer standaard 1 nacht", "other", 75.00, 180.00),
    ("Hotelkamer superior 1 nacht", "other", 110.00, 250.00),
    ("Ontbijt supplement hotel", "restaurant", 12.00, 22.00),
    ("Parking dagticket", "other", 5.00, 25.00),
    ("Parking 3 uur", "other", 3.00, 12.00),
    ("Vliegticket Brussel-Amsterdam", "food", 55.00, 150.00),
    ("Vliegticket Brussel-Londen", "food", 65.00, 200.00),
    ("Taxi rit", "other", 12.00, 45.00),
    ("Fietsverhuur dagpas", "food", 8.00, 15.00),
    ("Autoverhuur 1 dag", "other", 45.00, 120.00),
    ("Flixbus ticket", "food", 9.00, 35.00),
]

# ─── RECEIPT TYPE CONFIGURATION ──────────────────────────────────────────────

# (type_key, weight)  — must sum to 1.0
RECEIPT_TYPE_WEIGHTS = [
    ("grocery",      0.10),
    ("dining",       0.20),
    ("fuel",         0.15),
    ("subscription", 0.10),
    ("insurance",    0.05),
    ("healthcare",   0.10),
    ("office",       0.10),
    ("travel",       0.20),
]

RECEIPT_TYPE_CONFIG = {
    "grocery":      {"merchants": None,                   "items": None,               "category": None,          "n_items": (3, 8),  "prefix": "TKT"},
    "dining":       {"merchants": DINING_MERCHANTS,       "items": DINING_ITEMS,       "category": "Dining",      "n_items": (2, 7),  "prefix": "TKT"},
    "fuel":         {"merchants": FUEL_MERCHANTS,         "items": None,               "category": "Fuel",        "n_items": (1, 2),  "prefix": "PAY"},
    "subscription": {"merchants": SUBSCRIPTION_MERCHANTS, "items": SUBSCRIPTION_ITEMS, "category": "Subscriptions","n_items": (1, 1), "prefix": "INV"},
    "insurance":    {"merchants": INSURANCE_MERCHANTS,    "items": INSURANCE_ITEMS,    "category": "Insurance",   "n_items": (1, 2),  "prefix": "POL"},
    "healthcare":   {"merchants": HEALTHCARE_MERCHANTS,   "items": HEALTHCARE_ITEMS,   "category": "Healthcare",  "n_items": (1, 5),  "prefix": "MED"},
    "office":       {"merchants": OFFICE_MERCHANTS,       "items": OFFICE_ITEMS,       "category": "Office",      "n_items": (2, 7),  "prefix": "ORD"},
    "travel":       {"merchants": TRAVEL_MERCHANTS,       "items": TRAVEL_ITEMS,       "category": "Travel",      "n_items": (1, 4),  "prefix": "BKG"},
}


def load_font(size, bold_path=None):
    for path in ([bold_path] if bold_path else []) + FONT_CANDIDATES:
        if path and Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except (OSError, IOError):
                continue
    return ImageFont.load_default()


def weighted_pick(rng, weights):
    categories = [c for c, _ in weights]
    probs = [w for _, w in weights]
    return rng.choices(categories, weights=probs, k=1)[0]


def pick_item(rng, store_is_grocery):
    weights = GROCERY_STORE_WEIGHTS if store_is_grocery else OTHER_STORE_WEIGHTS
    category = weighted_pick(rng, weights)
    pool = CATEGORY_POOLS[category]
    return rng.choice(pool)


# ─── ITEM GENERATORS ─────────────────────────────────────────────────────────

def _generate_grocery_items(rng, is_grocery, n_items):
    weights = GROCERY_STORE_WEIGHTS if is_grocery else OTHER_STORE_WEIGHTS
    items = []
    seen = set()
    attempts = 0
    while len(items) < n_items and attempts < 40:
        attempts += 1
        category = weighted_pick(rng, weights)
        pool = CATEGORY_POOLS[category]
        name, vat_cat, pmin, pmax = rng.choice(pool)
        if name in seen:
            continue
        seen.add(name)
        qty = 1 if rng.random() < 0.82 else rng.randint(2, 4)
        unit_price = round(rng.uniform(pmin, pmax), 2)
        items.append({
            "description": name,
            "quantity": qty,
            "price": unit_price,
            "_vat": vat_cat,
            "_line_total": round(qty * unit_price, 2),
        })
    return items


def _generate_fuel_items(rng):
    fuel_name, min_l, max_l, min_ppl, max_ppl = rng.choice(FUEL_TYPES)
    liters = round(rng.uniform(min_l, max_l), 3)
    price_per_liter = round(rng.uniform(min_ppl, max_ppl), 3)
    total_price = round(liters * price_per_liter, 2)
    desc = f"{fuel_name} {liters:.3f}L @ {price_per_liter:.3f}/L"
    items = [{
        "description": desc,
        "quantity": 1,
        "price": total_price,
        "_vat": "other",
        "_line_total": total_price,
    }]
    # 20% chance of a small extra (car wash, oil, snack)
    if rng.random() < 0.20:
        extra_name, extra_vat, extra_min, extra_max = rng.choice(FUEL_EXTRAS)
        extra_price = round(rng.uniform(extra_min, extra_max), 2)
        items.append({
            "description": extra_name,
            "quantity": 1,
            "price": extra_price,
            "_vat": extra_vat,
            "_line_total": extra_price,
        })
    return items


def _generate_generic_items(rng, pool, n_items):
    items = []
    seen = set()
    attempts = 0
    while len(items) < n_items and attempts < 40:
        attempts += 1
        name, vat_cat, pmin, pmax = rng.choice(pool)
        if name in seen:
            continue
        seen.add(name)
        unit_price = round(rng.uniform(pmin, pmax), 2)
        items.append({
            "description": name,
            "quantity": 1,
            "price": unit_price,
            "_vat": vat_cat,
            "_line_total": unit_price,
        })
    return items


# ─── DATA GENERATION ─────────────────────────────────────────────────────────

def generate_receipt_data(rng, idx):
    receipt_type = weighted_pick(rng, RECEIPT_TYPE_WEIGHTS)
    cfg = RECEIPT_TYPE_CONFIG[receipt_type]

    if receipt_type == "grocery":
        store_name, is_grocery = rng.choice(STORES)
    else:
        store_name = rng.choice(cfg["merchants"])
        is_grocery = False

    street = rng.choice(STREETS)
    house_nr = rng.randint(1, 180)
    city, postal = rng.choice(CITIES)
    address = f"{street} {house_nr}, {postal} {city}"

    # Date within 2026
    start_2026 = datetime(2026, 1, 1)
    days_offset = rng.randint(0, 180)  # Jan 1 – Jun 30
    hour = rng.randint(8, 20)
    minute = rng.randint(0, 59)
    receipt_dt = start_2026 + timedelta(days=days_offset)
    receipt_dt = receipt_dt.replace(hour=hour, minute=minute, second=rng.randint(0, 59))

    # Generate items per type
    if receipt_type == "grocery":
        n_items = rng.randint(*cfg["n_items"])
        items = _generate_grocery_items(rng, is_grocery, n_items)
    elif receipt_type == "fuel":
        items = _generate_fuel_items(rng)
    else:
        n_min, n_max = cfg["n_items"]
        n_items = rng.randint(n_min, n_max)
        items = _generate_generic_items(rng, cfg["items"], n_items)

    subtotal = round(sum(it["_line_total"] for it in items), 2)

    # Belgian VAT: 6% food/transport, 12% restaurant, 21% other, 0% exempt
    vat_6  = round(sum(it["_line_total"] for it in items if it["_vat"] == "food")       * 0.06, 2)
    vat_12 = round(sum(it["_line_total"] for it in items if it["_vat"] == "restaurant") * 0.12, 2)
    vat_21 = round(sum(it["_line_total"] for it in items if it["_vat"] == "other")      * 0.21, 2)
    # "exempt" items contribute no VAT
    total = round(subtotal + vat_6 + vat_12 + vat_21, 2)

    prefix = cfg["prefix"]
    receipt_number = f"{prefix}-{receipt_dt.strftime('%Y%m%d')}-{rng.randint(0, 9999):04d}"

    if receipt_type == "grocery":
        category = "Groceries" if any(it["_vat"] == "food" for it in items) else "Shopping"
    else:
        category = cfg["category"]

    return {
        "store_name": store_name,
        "address": address,
        "datetime": receipt_dt,
        "items": items,
        "subtotal": subtotal,
        "vat_6": vat_6,
        "vat_12": vat_12,
        "vat_21": vat_21,
        "total": total,
        "receipt_number": receipt_number,
        "receipt_type": receipt_type,
        "category": category,
    }


def render_receipt_image(data, rng):
    paper_shade = rng.randint(245, 255)
    bg = (paper_shade, paper_shade, paper_shade - rng.randint(0, 4))

    # Estimate required height (extra line for BTW 12%)
    header_lines = 4  # store, address, date, separator
    item_lines = len(data["items"])
    footer_lines = 9  # sep, subtotal, vat6, vat12, vat21, total, sep, receipt_nr, thanks
    total_lines = header_lines + item_lines + footer_lines
    line_h = 22
    est_height = 60 + total_lines * line_h + 60
    height = max(CANVAS_MIN_HEIGHT, min(est_height, CANVAS_MAX_HEIGHT))

    img = Image.new("RGB", (CANVAS_WIDTH, height), bg)
    draw = ImageDraw.Draw(img)

    body_size = rng.randint(14, 16)
    header_size = rng.randint(18, 22)
    body_font = load_font(body_size)
    header_font = load_font(header_size, bold_path="C:/Windows/Fonts/consolab.ttf")

    y = 20

    def draw_centered(text, font, yy):
        bbox = draw.textbbox((0, 0), text, font=font)
        w = bbox[2] - bbox[0]
        jitter = rng.randint(-2, 2)
        draw.text(((CANVAS_WIDTH - w) // 2 + jitter, yy), text, fill=(20, 20, 20), font=font)

    def draw_row(left_text, right_text, font, yy, right_margin=20, left_margin=20):
        jitter_l = rng.randint(-1, 1)
        jitter_r = rng.randint(-1, 1)
        draw.text((left_margin + jitter_l, yy), left_text, fill=(20, 20, 20), font=font)
        if right_text:
            bbox = draw.textbbox((0, 0), right_text, font=font)
            rw = bbox[2] - bbox[0]
            draw.text((CANVAS_WIDTH - right_margin - rw + jitter_r, yy), right_text, fill=(20, 20, 20), font=font)

    def separator(yy):
        ch = rng.choice(["-", "-", "-", "="])
        sep = ch * 38
        draw.text((20, yy), sep, fill=(60, 60, 60), font=body_font)

    # Header
    draw_centered(data["store_name"], header_font, y)
    y += header_size + 8
    draw_centered(data["address"], body_font, y)
    y += line_h
    dt_str = data["datetime"].strftime("%d/%m/%Y  %H:%M")
    draw_centered(dt_str, body_font, y)
    y += line_h + 4

    separator(y)
    y += line_h

    # Items
    for it in data["items"]:
        qty = it["quantity"]
        line_total = it["_line_total"]
        desc = it["description"]
        if qty == 1:
            right = f"{line_total:.2f}"
        else:
            right = f"{qty} x {it['price']:.2f}  {line_total:.2f}"
        # Occasional tiny extra spacing
        if rng.random() < 0.08:
            y += 2
        draw_row(desc, right, body_font, y)
        y += line_h + rng.randint(-1, 1)

    y += 4
    separator(y)
    y += line_h

    # Totals block
    draw_row("Subtotaal", f"{data['subtotal']:.2f}", body_font, y)
    y += line_h
    if data["vat_6"] > 0:
        draw_row("BTW 6%", f"{data['vat_6']:.2f}", body_font, y)
        y += line_h
    if data.get("vat_12", 0) > 0:
        draw_row("BTW 12%", f"{data['vat_12']:.2f}", body_font, y)
        y += line_h
    if data["vat_21"] > 0:
        draw_row("BTW 21%", f"{data['vat_21']:.2f}", body_font, y)
        y += line_h

    y += 2
    total_font = load_font(body_size + 2, bold_path="C:/Windows/Fonts/consolab.ttf")
    draw_row("TOTAAL EUR", f"{data['total']:.2f}", total_font, y)
    y += line_h + 6

    separator(y)
    y += line_h

    draw_centered(data["receipt_number"], body_font, y)
    y += line_h
    draw_centered("BEDANKT - MERCI", body_font, y)

    return img


def write_ground_truth(data, path):
    payload = {
        "invoice_number": data["receipt_number"],
        "date": data["datetime"].strftime("%Y-%m-%d"),
        "seller_name": data["store_name"],
        "category": data["category"],
        "items": [
            {
                "description": it["description"],
                "quantity": it["quantity"],
                "price": it["price"],
            }
            for it in data["items"]
        ],
        "total": data["total"],
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def get_supabase_client() -> Client:
    """Load .env and return a Supabase admin client."""
    # Look for .env in this dir or the quick-file-ai frontend dir
    env_path = ROOT / ".env"
    if not env_path.exists():
        # Try parent or sibling dirs
        for candidate in [ROOT.parent / "quick-file-ai" / ".env",
                          ROOT.parent / ".env"]:
            if candidate.exists():
                env_path = candidate
                break

    load_dotenv(env_path)

    url = os.getenv("SUPABASE_URL") or os.getenv("VITE_SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_ANON_KEY") or os.getenv("VITE_SUPABASE_ANON_KEY")

    if not url or not key:
        raise RuntimeError(
            f"Missing SUPABASE_URL or key in {env_path}\n"
            f"Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in your .env"
        )
    return create_client(url, key)


# Tag so we can find and delete synthetic receipts later
SYNTHETIC_TAG = "SYNTHETIC_GENERATED"


def upload_to_supabase(supabase: Client, data: dict, img_path: Path, user_id: str):
    """Upload one receipt image + data to Supabase (mirrors index.ts logic)."""
    receipt_id = str(uuid.uuid4())
    storage_path = f"{user_id}/{receipt_id}.png"

    # Upload image to storage bucket "receipts"
    with open(img_path, "rb") as f:
        supabase.storage.from_("receipts").upload(
            storage_path, f.read(), {"content-type": "image/png"}
        )

    # Get public URL
    image_url = supabase.storage.from_("receipts").get_public_url(storage_path)

    # Insert into receipts table (same columns as index.ts)
    supabase.table("receipts").insert({
        "id": receipt_id,
        "user_id": user_id,
        "merchant_name": data["store_name"],
        "date": data["datetime"].strftime("%Y-%m-%d"),
        "total_amount": data["total"],
        "tax": round(data["vat_6"] + data.get("vat_12", 0) + data["vat_21"], 2),
        "category": data["category"],
        "image_url": image_url,
        "raw_extracted_text": json.dumps({
            "merchant_name": data["store_name"],
            "date": data["datetime"].strftime("%Y-%m-%d"),
            "total_amount": data["total"],
            "category": data["category"],
            "items": [{"description": it["description"], "quantity": it["quantity"], "price": it["price"]} for it in data["items"]],
        }),
        "status": "extracted",
        "notes": SYNTHETIC_TAG,  # tag for easy cleanup
    }).execute()

    # Insert line items (same as index.ts)
    item_rows = [{
        "receipt_id": receipt_id,
        "description": it["description"],
        "quantity": it["quantity"],
        "price": it["price"],
    } for it in data["items"]]

    if item_rows:
        supabase.table("receipt_items").insert(item_rows).execute()

    return receipt_id


def clean_supabase():
    """Delete all synthetic receipts from Supabase."""
    supabase = get_supabase_client()

    # Find all synthetic receipts by our tag
    result = supabase.table("receipts").select("id, user_id, image_url").eq(
        "notes", SYNTHETIC_TAG
    ).execute()

    rows = result.data or []
    if not rows:
        print("No synthetic receipts found in Supabase.")
        return

    receipt_ids = [r["id"] for r in rows]

    # Delete line items first (foreign key)
    for rid in receipt_ids:
        supabase.table("receipt_items").delete().eq("receipt_id", rid).execute()

    # Delete storage files
    for r in rows:
        if r.get("user_id"):
            path = f"{r['user_id']}/{r['id']}.png"
            try:
                supabase.storage.from_("receipts").remove([path])
            except Exception:
                pass

    # Delete receipt rows
    supabase.table("receipts").delete().eq("notes", SYNTHETIC_TAG).execute()

    print(f"Deleted {len(receipt_ids)} synthetic receipts from Supabase.")

def clean_output():
    deleted = 0
    for sub in (IMAGES_DIR, LABELS_DIR):
        if sub.exists():
            for f in sub.iterdir():
                if f.is_file():
                    f.unlink()
                    deleted += 1
            sub.rmdir()
    if DATASET_FILE.exists():
        DATASET_FILE.unlink()
        deleted += 1
    if OUTPUT_DIR.exists() and not any(OUTPUT_DIR.iterdir()):
        OUTPUT_DIR.rmdir()
    print(f"Deleted {deleted} files.")


def generate(count, seed, upload=False, user_id=None):
    rng = random.Random(seed)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    supabase = None
    if upload:
        supabase = get_supabase_client()
        if not user_id:
            raise RuntimeError("--user-id is required when using --upload")
        print(f"Will upload to Supabase as user {user_id}")

    with DATASET_FILE.open("w", encoding="utf-8") as ds_file:
        for i in range(1, count + 1):
            stem = f"receipt_{i:04d}"
            img_path = IMAGES_DIR / f"{stem}.png"
            json_path = LABELS_DIR / f"{stem}.json"

            data = generate_receipt_data(rng, i)
            img = render_receipt_image(data, rng)
            img.save(img_path, "PNG")
            payload = write_ground_truth(data, json_path)

            rel_img = img_path.relative_to(ROOT).as_posix()
            ds_file.write(json.dumps({"image_path": rel_img, "data": payload}, ensure_ascii=False) + "\n")

            if supabase:
                upload_to_supabase(supabase, data, img_path, user_id)

            if i % 50 == 0:
                print(f"{'Generated + uploaded' if upload else 'Generated'} {i}/{count}")

    print(f"Done. {count} receipts in {OUTPUT_DIR.relative_to(ROOT).as_posix()}/")
    if upload:
        print(f"All {count} receipts uploaded to Supabase.")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic Belgian receipts.")
    parser.add_argument("--count", type=int, default=500, help="Number of receipts (default: 500)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--clean", action="store_true", help="Delete all generated output and exit")
    parser.add_argument("--upload", action="store_true", help="Also upload to Supabase")
    parser.add_argument("--user-id", type=str, help="Supabase user UUID (required with --upload)")
    parser.add_argument("--clean-supabase", action="store_true", help="Delete synthetic receipts from Supabase")
    args = parser.parse_args()

    if args.clean_supabase:
        clean_supabase()
        return

    if args.clean:
        clean_output()
        return

    generate(args.count, args.seed, upload=args.upload, user_id=args.user_id)


if __name__ == "__main__":
    main()
