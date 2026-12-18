import sys
from pathlib import Path

# Ensure ai-engine directory is on sys.path
AI_ENGINE_ROOT = Path(__file__).resolve().parent
if str(AI_ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_ROOT))

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from config import STORAGE_DIR
from database import init_db
from api.routes import router

init_db()

app = FastAPI(
    title="RubberVision AI Engine",
    description="Dual AI Engine (YOLOv8 + Random Forest) for Hevea brasiliensis Leaf Disease Detection & Diagnosis",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/storage", StaticFiles(directory=str(STORAGE_DIR)), name="storage")
app.include_router(router)


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
