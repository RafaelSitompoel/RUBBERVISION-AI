from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
AI_ENGINE_DIR = BASE_DIR / "ai-engine"
STORAGE_DIR = BASE_DIR / "storage"
SCANS_DIR = STORAGE_DIR / "scans"
DETECTIONS_DIR = STORAGE_DIR / "detections"
MODELS_DIR = STORAGE_DIR / "models"
DATASETS_DIR = STORAGE_DIR / "datasets"
PLOTS_DIR = STORAGE_DIR / "plots"

DB_PATH = STORAGE_DIR / "rubbervision.db"
DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"

for _d in (STORAGE_DIR, SCANS_DIR, DETECTIONS_DIR, MODELS_DIR, DATASETS_DIR, PLOTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
