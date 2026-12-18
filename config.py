"""Central settings. Change numbers here, not inside the stage files."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

SENSOR_FILE = "01_machine_sensor_history.csv"
MAINTENANCE_FILE = "02_maintenance_and_incidents.csv"
CORPUS_FILE = "03_engineering_knowledge_corpus.txt"

# Stage 2 / 3
SENSOR_FEATURES = ["temperature_c", "vibration_mm_s", "pressure_psi",
                   "rpm", "motor_current_a", "load_fraction"]
AVG_FEATURES = ["temperature_c", "vibration_mm_s"]   # these also get a moving average
ROLL_WINDOW = 4            # readings are 6 h apart, so 4 readings = 24 h
TRAIN_FRACTION = 0.5       # older half of the timeline trains the model
CONTAMINATION = 0.05       # assumed share of unusual readings (tune it)
RANDOM_STATE = 42
Z_MIN = 2.0                # a sensor is "contributing" if it is >= 2 std from the machine's normal
MAX_CONTRIB = 3

# Stage 4
RECENT_WINDOW = 10         # last 10 readings are used for persistence
SEVERE_SCORE = -0.10       # score at which severity points reach their maximum
STRONG_SCORE = -0.08       # strong anomaly on a High-criticality machine => at least High
PRIORITY_HIGH = 70
PRIORITY_MEDIUM = 40
CRITICALITY_POINTS = {"Low": 10, "Medium": 20, "High": 30}

# Stage 5
TOP_K = 3
MIN_SIMILARITY = 0.05

# Stage 6
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
