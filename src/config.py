from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DATASETS_DIR = ROOT / "Datasets"
RAW_PRICE_PATH = DATASETS_DIR / "yfinance" / "vaccine_stocks_2018_2023.csv"
WHO_DAILY_PATH = DATASETS_DIR / "who" / "WHO-COVID-19-global-daily-data.csv"
OWID_VACCINATIONS_PATH = DATASETS_DIR / "owid" / "vaccinations.csv"
WHO_VACCINE_UPTAKE_PATH = DATASETS_DIR / "who" / "COV_VAC_UPTAKE_2021_2023.csv"

DATA_DIR = ROOT / "data"
EXTERNAL_DIR = DATA_DIR / "external"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = ROOT / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"

START_DATE = "2018-01-01"
END_DATE = "2023-12-31"
TRAIN_END = "2020-12-31"
VALIDATION_END = "2021-12-31"

COMPANY_TICKERS = [
    "MRNA",
    "BNTX",
    "PFE",
    "JNJ",
    "AZN",
    "NVAX",
    "GILD",
    "MRK",
    "ABBV",
    "BMY",
    "LLY",
]

MARKET_TICKERS = ["SPY", "QQQ", "XLV", "IBB", "XBI"]
CORE_MARKET_TICKERS = ["SPY", "QQQ", "XLV"]


def ensure_directories() -> None:
    for path in [
        EXTERNAL_DIR,
        PROCESSED_DIR,
        TABLES_DIR,
        FIGURES_DIR,
        MODELS_DIR,
        ROOT / "notebooks",
        ROOT / "paper",
    ]:
        path.mkdir(parents=True, exist_ok=True)

