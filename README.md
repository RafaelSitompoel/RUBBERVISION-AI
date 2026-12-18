# RubberVision AI — Intelligent Rubber Tree (*Hevea brasiliensis*) Leaf Disease Detection & Diagnosis System

RubberVision AI is a full-stack Dual-AI agricultural pathology platform combining **YOLOv8 object detection** and **Random Forest classification** (80 engineered HSV/RGB/LBP/GLCM features) with a **Vue.js 3 + Bootstrap 5 + Chart.js** dark botanical dashboard.

## Architecture
- **Frontend**: Vue 3 (Composition API), Vite, Axios, Chart.js, Bootstrap 5 (`frontend/`)
- **AI Engine & API**: Python, FastAPI, SQLAlchemy + SQLite, Ultralytics YOLOv8, PyTorch, Scikit-learn, Scikit-image, OpenCV, Matplotlib, Seaborn (`ai-engine/`)
- **Storage**: Scans, annotated detections, trained models (`best.pt`, `random_forest.pkl`, `feature_scaler.pkl`), datasets, and SQLite database (`storage/`)

## Real Dataset
- **Rubber Tree Leaf Disease PH**: `https://huggingface.co/datasets/dffesalbon/rubber-tree-leaf-disease-ph-labeled` (DOI: `10.57967/hf/7976`), 455 real *Hevea brasiliensis* leaf images across 4 classes (`ALGAL SPOT`, `LEAF SPOT`, `NO DISEASE`, `POWDERY MILDEW`).
- Supports custom ZIP dataset import (YOLO `data.yaml` or class folder layouts) with automatic corruption detection, SHA-256/dHash deduplication, CV lesion/leaf segmentation annotation, and reproducible stratified train/val/test splitting.

## Running Locally
1. **Start Python FastAPI AI Engine**:
   ```powershell
   cd ai-engine
   python main.py
   ```
   API runs at `http://127.0.0.1:8000` (Swagger docs at `/docs`).

2. **Start Vue.js 3 Frontend**:
   ```powershell
   cd frontend
   npm.cmd run dev
   ```
   Dashboard runs at `http://localhost:5173`.
