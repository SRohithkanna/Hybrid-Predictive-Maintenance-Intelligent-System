"""STAGE 1 - Data ingestion.
Input : the three files in data/
Output: sensor_df, maintenance_df, docs_text
"""
import pandas as pd
from config import DATA_DIR, SENSOR_FILE, MAINTENANCE_FILE, CORPUS_FILE, SENSOR_FEATURES

REQUIRED_SENSOR_COLS = ["reading_id", "machine_id", "plant", "machine_type",
                        "business_criticality", "timestamp"] + SENSOR_FEATURES
REQUIRED_MAINT_COLS = ["record_id", "machine_id", "event_timestamp", "record_type",
                       "component", "severity", "technician_observation"]


def _read_csv(path, required):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}. Put it in the data/ folder.")
    df = pd.read_csv(path)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    return df


def load_data(data_dir=DATA_DIR):
    sensor_df = _read_csv(data_dir / SENSOR_FILE, REQUIRED_SENSOR_COLS)
    maintenance_df = _read_csv(data_dir / MAINTENANCE_FILE, REQUIRED_MAINT_COLS)
    corpus_path = data_dir / CORPUS_FILE
    # The app still runs without the corpus; retrieval just returns nothing.
    docs_text = corpus_path.read_text(encoding="utf-8", errors="ignore") if corpus_path.exists() else ""
    return sensor_df, maintenance_df, docs_text
