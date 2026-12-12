import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_CSV = ROOT / "data" / "hotel_bookings.csv"
MODEL_PATH = ROOT / "models" / "cancel_model.joblib"
RESULTS_DIR = ROOT / "results"

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
APP_PASSCODE = os.environ.get("APP_PASSCODE", "")
LLM_MODEL = "openai/gpt-oss-120b"

HOTELS = ("City Hotel", "Resort Hotel")
CAPACITY = {"City Hotel": 226, "Resort Hotel": 187}

DATA_TODAY = date(2017, 6, 1)
HORIZON_NIGHTS = 60
ALERT_WINDOW_DAYS = 45
MAX_ALERTS = 150

LIKELY, UNLIKELY = 0.6, 0.3
MIN_GROUP = 5
MAX_QUERY_ROWS = 60
BULK_CONFIRM_LIMIT = 20
SEED = 42
EUR_TO_CAD = 1.57
