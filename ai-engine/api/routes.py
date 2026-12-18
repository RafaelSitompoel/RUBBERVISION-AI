import csv
import io
import json
import shutil
import threading
import zipfile
from pathlib import Path
from typing import Optional, List, Dict, Any
import pandas as pd
import torch
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from config import DATASETS_DIR, MODELS_DIR, STORAGE_DIR
from database.db import get_db
from database.models import (
    Dataset,
    DiseaseClass,
    DatasetImage,
    AIModel,
    TrainingRun,
    Project,
    ScanRecord,
    Notification,
    AppSetting,
)
from dataset.manager import (
    REGISTERED_PUBLIC_DATASETS,
    download_public_dataset,
    import_zip_dataset,
    register_and_scan_dataset,
)
from evaluation.analytics import get_full_analytics
from inference.predictor import predictor
from random_forest.trainer import run_rf_training
from reports.treatments import DISEASE_KNOWLEDGE_BASE, get_treatment_info
from yolo.trainer import run_yolo_training

router = APIRouter(prefix="/api")


class DownloadDatasetReq(BaseModel):
    preset_key: str = "rubber-tree-leaf-disease-ph"


class YoloTrainReq(BaseModel):
    dataset_id: Optional[int] = None
    epochs: int = 15
    batch_size: int = 8
    imgsz: int = 416
    lr0: float = 0.01
    optimizer: str = "auto"
    device: str = "auto"
    base_weights: str = "yolov8n.pt"


class RFTrainReq(BaseModel):
    dataset_id: Optional[int] = None
    n_estimators: int = 200
    max_depth: int = 20
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    random_state: int = 42
    cv_folds: int = 5


class AnnotationUpdateReq(BaseModel):
    boxes: List[Dict[str, Any]]


class ProjectReq(BaseModel):
    name: str
    location: str = ""
    tree_count: int = 0
    clone_variety: str = "Hevea brasiliensis"
    description: str = ""


class SettingsReq(BaseModel):
    settings: Dict[str, str]


@router.get("/health")
def health_check():
    status = predictor.get_status()
    return {
        "status": "online",
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        **status,
    }


@router.get("/dashboard")
def get_dashboard(db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.is_active == True).first()
    yolo_model = db.query(AIModel).filter(AIModel.model_type == "yolo", AIModel.is_active == True).first()
    rf_model = db.query(AIModel).filter(AIModel.model_type == "random_forest", AIModel.is_active == True).first()
    total_scans = db.query(ScanRecord).count()
    latest_scan = db.query(ScanRecord).order_by(ScanRecord.created_at.desc()).first()
    recent_scans = db.query(ScanRecord).order_by(ScanRecord.created_at.desc()).limit(8).all()

    yolo_metrics = json.loads(yolo_model.metrics_json) if yolo_model and yolo_model.metrics_json else {}
    rf_metrics = json.loads(rf_model.metrics_json) if rf_model and rf_model.metrics_json else {}

    classes = []
    if ds:
        classes = [
            {
                "id": c.id,
                "name": c.name,
                "display_name": c.display_name,
                "image_count": c.image_count,
                "is_healthy": c.is_healthy,
            }
            for c in db.query(DiseaseClass).filter(DiseaseClass.dataset_id == ds.id).order_by(DiseaseClass.class_index).all()
        ]

    return {
        "total_dataset_images": ds.total_images if ds else 0,
        "total_disease_classes": ds.total_classes if ds else 0,
        "total_training_images": ds.train_count if ds else 0,
        "total_validation_images": ds.val_count if ds else 0,
        "total_testing_images": ds.test_count if ds else 0,
        "dataset_status": ds.status if ds else "Not Loaded",
        "dataset_name": ds.name if ds else "No Dataset",
        "yolo_status": yolo_model.status if yolo_model else "Not Trained",
        "yolo_performance": {
            "mAP50": yolo_metrics.get("mAP50"),
            "precision": yolo_metrics.get("precision"),
            "recall": yolo_metrics.get("recall"),
        } if yolo_model else None,
        "rf_status": rf_model.status if rf_model else "Not Trained",
        "rf_accuracy": rf_metrics.get("accuracy") if rf_model else None,
        "rf_f1": rf_metrics.get("f1_score") if rf_model else None,
        "total_disease_scans": total_scans,
        "latest_detection": {
            "scan_uid": latest_scan.scan_uid,
            "final_disease": latest_scan.final_disease,
            "yolo_confidence": latest_scan.yolo_confidence,
            "rf_probability": latest_scan.rf_probability,
            "severity_score": latest_scan.severity_score,
            "severity_level": latest_scan.severity_level,
            "detection_image": latest_scan.detection_image_path,
            "original_image": latest_scan.original_image_path,
            "created_at": latest_scan.created_at.isoformat() if latest_scan.created_at else None,
        } if latest_scan else None,
        "classes": classes,
        "recent_scans": [
            {
                "id": s.id,
                "scan_uid": s.scan_uid,
                "final_disease": s.final_disease,
                "yolo_disease": s.yolo_disease,
                "yolo_confidence": s.yolo_confidence,
                "rf_disease": s.rf_disease,
                "rf_probability": s.rf_probability,
                "severity_score": s.severity_score,
                "severity_level": s.severity_level,
                "models_agree": s.models_agree,
                "needs_review": s.needs_review,
                "processing_time_ms": s.processing_time_ms,
                "detection_image": s.detection_image_path,
                "created_at": s.created_at.isoformat() if s.created_at else None,
            }
            for s in recent_scans
        ],
    }


@router.get("/datasets/presets")
def list_dataset_presets():
    return {"presets": REGISTERED_PUBLIC_DATASETS}


@router.get("/datasets")
def list_datasets(db: Session = Depends(get_db)):
    datasets = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    out = []
    for d in datasets:
        classes = db.query(DiseaseClass).filter(DiseaseClass.dataset_id == d.id).order_by(DiseaseClass.class_index).all()
        out.append({
            "id": d.id,
            "name": d.name,
            "source_url": d.source_url,
            "license": d.license,
            "status": d.status,
            "total_images": d.total_images,
            "total_classes": d.total_classes,
            "train_count": d.train_count,
            "val_count": d.val_count,
            "test_count": d.test_count,
            "corrupted_count": d.corrupted_count,
            "duplicate_count": d.duplicate_count,
            "missing_labels_count": d.missing_labels_count,
            "annotation_mode": d.annotation_mode,
            "is_active": d.is_active,
            "created_at": d.created_at.isoformat() if d.created_at else None,
            "classes": [
                {
                    "id": c.id,
                    "class_index": c.class_index,
                    "name": c.name,
                    "display_name": c.display_name,
                    "scientific_name": c.scientific_name,
                    "image_count": c.image_count,
                    "is_healthy": c.is_healthy,
                }
                for c in classes
            ],
        })
    return {"datasets": out}


@router.post("/datasets/download")
def api_download_dataset(req: DownloadDatasetReq, db: Session = Depends(get_db)):
    try:
        meta = download_public_dataset(db, req.preset_key)
        return {"message": "Dataset downloaded and processed successfully", "metadata": meta}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/datasets/import-zip")
async def api_import_zip(
    file: UploadFile = File(...),
    dataset_name: str = Form("Imported Rubber Dataset"),
    source_url: str = Form(""),
    license_str: str = Form("User Imported"),
    db: Session = Depends(get_db),
):
    tmp_zip = DATASETS_DIR / f"upload_{file.filename}"
    try:
        content = await file.read()
        tmp_zip.write_bytes(content)
        meta = import_zip_dataset(db, tmp_zip, dataset_name, source_url, license_str)
        return {"message": "ZIP dataset imported and processed", "metadata": meta}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        tmp_zip.unlink(missing_ok=True)


@router.post("/datasets/{dataset_id}/rescan")
def api_rescan_dataset(dataset_id: int, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found")
    meta = register_and_scan_dataset(
        db=db,
        name=ds.name,
        root_path=Path(ds.root_path),
        source_url=ds.source_url,
        license_str=ds.license,
        auto_split=True,
        auto_annotate_cv=True,
    )
    return {"message": "Dataset rescanned", "metadata": meta}


@router.get("/datasets/active/images")
def list_active_dataset_images(
    class_name: Optional[str] = None,
    split: Optional[str] = None,
    search: Optional[str] = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(24, ge=1, le=100),
    db: Session = Depends(get_db),
):
    ds = db.query(Dataset).filter(Dataset.is_active == True).first()
    if not ds:
        return {"images": [], "total": 0, "page": page, "page_size": page_size}

    q = db.query(DatasetImage).filter(DatasetImage.dataset_id == ds.id)
    if class_name:
        dc = db.query(DiseaseClass).filter(DiseaseClass.dataset_id == ds.id, DiseaseClass.name == class_name).first()
        if dc:
            q = q.filter(DatasetImage.class_id == dc.id)
    if split:
        q = q.filter(DatasetImage.split == split)
    if search:
        q = q.filter(DatasetImage.filename.ilike(f"%{search}%"))

    total = q.count()
    items = q.order_by(DatasetImage.id).offset((page - 1) * page_size).limit(page_size).all()
    class_lookup = {
        c.id: c.name for c in db.query(DiseaseClass).filter(DiseaseClass.dataset_id == ds.id).all()
    }
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "images": [
            {
                "id": img.id,
                "filename": img.filename,
                "class_name": class_lookup.get(img.class_id, "Unknown"),
                "split": img.split,
                "width": img.width,
                "height": img.height,
                "is_corrupted": img.is_corrupted,
                "is_duplicate": img.is_duplicate,
                "has_label": img.has_label,
                "annotation_valid": img.annotation_valid,
                "annotation_source": img.annotation_source,
                "boxes": json.loads(img.annotation_json or "[]"),
                "url": f"/api/datasets/image-file/{img.id}",
            }
            for img in items
        ],
    }


@router.get("/datasets/image-file/{image_id}")
def serve_dataset_image(image_id: int, db: Session = Depends(get_db)):
    img = db.query(DatasetImage).filter(DatasetImage.id == image_id).first()
    if not img or not Path(img.filepath).exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(img.filepath)


@router.put("/datasets/images/{image_id}/annotations")
def update_image_annotations(image_id: int, req: AnnotationUpdateReq, db: Session = Depends(get_db)):
    img = db.query(DatasetImage).filter(DatasetImage.id == image_id).first()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")
    img.annotation_json = json.dumps(req.boxes)
    img.has_label = len(req.boxes) > 0
    img.annotation_valid = len(req.boxes) > 0
    img.annotation_source = "manual_edited"
    lbl_path = Path(img.label_path) if img.label_path else Path(img.filepath).with_suffix(".txt")
    lbl_path.write_text(
        "\n".join(
            f"{b['class_id']} {b['cx']:.6f} {b['cy']:.6f} {b['w']:.6f} {b['h']:.6f}"
            for b in req.boxes
        ) + ("\n" if req.boxes else ""),
        encoding="utf-8",
    )
    img.label_path = str(lbl_path)
    db.commit()
    return {"message": "Annotations updated", "boxes": req.boxes}


@router.get("/datasets/active/export")
def export_active_dataset(db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.is_active == True).first()
    if not ds:
        raise HTTPException(status_code=404, detail="No active dataset")
    yolo_dir = Path(ds.root_path).parent / "yolo_formatted"
    if not yolo_dir.exists():
        raise HTTPException(status_code=404, detail="Formatted YOLO dataset not found")
    zip_out = STORAGE_DIR / "rubbervision_yolo_export.zip"
    if zip_out.exists():
        zip_out.unlink()
    shutil.make_archive(str(zip_out.with_suffix("")), "zip", str(yolo_dir))
    return FileResponse(str(zip_out), filename="rubbervision_yolo_dataset.zip", media_type="application/zip")


@router.post("/training/yolo")
def start_yolo_training(req: YoloTrainReq, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.id == req.dataset_id).first() if req.dataset_id else db.query(Dataset).filter(Dataset.is_active == True).first()
    if not ds or ds.total_images == 0:
        raise HTTPException(status_code=400, detail="No valid dataset available for training.")

    run = TrainingRun(
        model_type="yolo",
        status="pending",
        progress=0.0,
        total_epochs=req.epochs,
        message="Queued YOLOv8 training...",
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    t = threading.Thread(
        target=run_yolo_training,
        kwargs={
            "run_id": run.id,
            "dataset_id": ds.id,
            "epochs": req.epochs,
            "batch_size": req.batch_size,
            "imgsz": req.imgsz,
            "lr0": req.lr0,
            "optimizer": req.optimizer,
            "device_pref": req.device,
            "base_weights": req.base_weights,
        },
        daemon=True,
    )
    t.start()
    return {"run_id": run.id, "status": "pending", "message": "YOLOv8 training started"}


@router.post("/training/random-forest")
def start_rf_training(req: RFTrainReq, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.id == req.dataset_id).first() if req.dataset_id else db.query(Dataset).filter(Dataset.is_active == True).first()
    if not ds or ds.total_images == 0:
        raise HTTPException(status_code=400, detail="No valid dataset available for training.")

    run = TrainingRun(
        model_type="random_forest",
        status="pending",
        progress=0.0,
        total_epochs=ds.total_images,
        message="Queued Random Forest training...",
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    t = threading.Thread(
        target=run_rf_training,
        kwargs={
            "run_id": run.id,
            "dataset_id": ds.id,
            "n_estimators": req.n_estimators,
            "max_depth": req.max_depth,
            "min_samples_split": req.min_samples_split,
            "min_samples_leaf": req.min_samples_leaf,
            "random_state": req.random_state,
            "cv_folds": req.cv_folds,
        },
        daemon=True,
    )
    t.start()
    return {"run_id": run.id, "status": "pending", "message": "Random Forest training started"}


@router.get("/training/runs")
def list_training_runs(model_type: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(TrainingRun)
    if model_type:
        q = q.filter(TrainingRun.model_type == model_type)
    runs = q.order_by(TrainingRun.started_at.desc()).limit(20).all()
    return {
        "runs": [
            {
                "id": r.id,
                "model_type": r.model_type,
                "status": r.status,
                "progress": r.progress,
                "current_epoch": r.current_epoch,
                "total_epochs": r.total_epochs,
                "message": r.message,
                "logs": json.loads(r.logs_json or "[]"),
                "metrics": json.loads(r.metrics_json or "{}"),
                "started_at": r.started_at.isoformat() if r.started_at else None,
                "finished_at": r.finished_at.isoformat() if r.finished_at else None,
            }
            for r in runs
        ]
    }


@router.get("/training/runs/{run_id}")
def get_training_run(run_id: int, db: Session = Depends(get_db)):
    r = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
    if not r:
        raise HTTPException(status_code=404, detail="Training run not found")
    return {
        "id": r.id,
        "model_type": r.model_type,
        "status": r.status,
        "progress": r.progress,
        "current_epoch": r.current_epoch,
        "total_epochs": r.total_epochs,
        "message": r.message,
        "logs": json.loads(r.logs_json or "[]"),
        "metrics": json.loads(r.metrics_json or "{}"),
        "started_at": r.started_at.isoformat() if r.started_at else None,
        "finished_at": r.finished_at.isoformat() if r.finished_at else None,
    }


@router.get("/models")
def list_models(db: Session = Depends(get_db)):
    models = db.query(AIModel).order_by(AIModel.created_at.desc()).all()
    return {
        "models": [
            {
                "id": m.id,
                "model_type": m.model_type,
                "name": m.name,
                "version": m.version,
                "training_date": m.training_date.isoformat() if m.training_date else None,
                "dataset_name": m.dataset_name,
                "status": m.status,
                "metrics": json.loads(m.metrics_json or "{}"),
                "config": json.loads(m.config_json or "{}"),
                "file_path": m.file_path,
                "file_size_mb": round(m.file_size_bytes / (1024 * 1024), 2) if m.file_size_bytes else 0.0,
                "is_active": m.is_active,
            }
            for m in models
        ]
    }


@router.post("/models/{model_id}/activate")
def activate_model(model_id: int, db: Session = Depends(get_db)):
    m = db.query(AIModel).filter(AIModel.id == model_id).first()
    if not m:
        raise HTTPException(status_code=404, detail="Model not found")
    db.query(AIModel).filter(AIModel.model_type == m.model_type).update({AIModel.is_active: False})
    m.is_active = True
    db.commit()
    predictor.reload_if_needed()
    return {"message": f"Activated {m.name} ({m.version})"}


@router.post("/scan")
async def scan_leaf_image(
    file: UploadFile = File(...),
    plant_name: str = Form("Hevea brasiliensis (Rubber Tree)"),
    project_id: Optional[int] = Form(None),
    conf_threshold: float = Form(0.25),
    notes: str = Form(""),
    db: Session = Depends(get_db),
):
    try:
        image_bytes = await file.read()
        result = predictor.predict(
            db=db,
            image_bytes=image_bytes,
            original_filename=file.filename or "scan.jpg",
            plant_name=plant_name,
            project_id=project_id,
            conf_threshold=conf_threshold,
            notes=notes,
        )
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.get("/scans")
def list_scans(
    search: Optional[str] = None,
    disease: Optional[str] = None,
    sort_by: str = "created_at",
    order: str = "desc",
    db: Session = Depends(get_db),
):
    q = db.query(ScanRecord)
    if search:
        q = q.filter(
            (ScanRecord.scan_uid.ilike(f"%{search}%"))
            | (ScanRecord.final_disease.ilike(f"%{search}%"))
            | (ScanRecord.plant_name.ilike(f"%{search}%"))
        )
    if disease:
        q = q.filter(ScanRecord.final_disease.ilike(f"%{disease}%"))

    sort_col = getattr(ScanRecord, sort_by, ScanRecord.created_at)
    q = q.order_by(sort_col.desc() if order == "desc" else sort_col.asc())
    scans = q.all()
    return {
        "scans": [
            {
                "id": s.id,
                "scan_uid": s.scan_uid,
                "plant_name": s.plant_name,
                "project_id": s.project_id,
                "original_image": s.original_image_path,
                "detection_image": s.detection_image_path,
                "yolo_disease": s.yolo_disease,
                "yolo_confidence": s.yolo_confidence,
                "rf_disease": s.rf_disease,
                "rf_probability": s.rf_probability,
                "final_disease": s.final_disease,
                "models_agree": s.models_agree,
                "needs_review": s.needs_review,
                "severity_score": s.severity_score,
                "severity_level": s.severity_level,
                "detected_regions_count": s.detected_regions_count,
                "processing_time_ms": s.processing_time_ms,
                "created_at": s.created_at.isoformat() if s.created_at else None,
            }
            for s in scans
        ]
    }


@router.get("/scans/export-csv")
def export_scans_csv(db: Session = Depends(get_db)):
    scans = db.query(ScanRecord).order_by(ScanRecord.created_at.desc()).all()
    buf = io.StringIO()
    buf.write("\ufeff")
    writer = csv.writer(buf)
    writer.writerow([
        "Scan ID", "Date", "Plant Name", "Final Diagnosis", "YOLO Result", "YOLO Confidence (%)",
        "RF Result", "RF Probability (%)", "Models Agree", "Needs Review", "Severity (%)", "Severity Level",
        "Detected Regions", "Leaf Area (px)", "Lesion Area (px)", "Processing Time (ms)", "Diagnosis Summary"
    ])
    for s in scans:
        writer.writerow([
            s.scan_uid,
            s.created_at.isoformat() if s.created_at else "",
            s.plant_name,
            s.final_disease,
            s.yolo_disease,
            round(s.yolo_confidence * 100, 2),
            s.rf_disease,
            round(s.rf_probability * 100, 2),
            s.models_agree,
            s.needs_review,
            s.severity_score,
            s.severity_level,
            s.detected_regions_count,
            s.leaf_area_px,
            s.lesion_area_px,
            s.processing_time_ms,
            s.diagnosis_summary,
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue().encode("utf-8")]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=rubbervision_scan_history.csv"},
    )


@router.get("/scans/export-excel")
def export_scans_excel(db: Session = Depends(get_db)):
    scans = db.query(ScanRecord).order_by(ScanRecord.created_at.desc()).all()
    rows = [
        {
            "Scan ID": s.scan_uid,
            "Date": s.created_at.isoformat() if s.created_at else "",
            "Plant Name": s.plant_name,
            "Final Diagnosis": s.final_disease,
            "YOLO Result": s.yolo_disease,
            "YOLO Confidence (%)": round(s.yolo_confidence * 100, 2),
            "RF Result": s.rf_disease,
            "RF Probability (%)": round(s.rf_probability * 100, 2),
            "Models Agree": s.models_agree,
            "Needs Review": s.needs_review,
            "Severity (%)": s.severity_score,
            "Severity Level": s.severity_level,
            "Detected Regions": s.detected_regions_count,
            "Leaf Area (px)": s.leaf_area_px,
            "Lesion Area (px)": s.lesion_area_px,
            "Processing Time (ms)": s.processing_time_ms,
            "Diagnosis Summary": s.diagnosis_summary,
        }
        for s in scans
    ]
    df = pd.DataFrame(rows)
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Scan History")
    out.seek(0)
    return StreamingResponse(
        out,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment; filename=rubbervision_scan_history.xlsx"},
    )


@router.get("/datasets/active/export-csv")
def export_dataset_csv(db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.is_active == True).first()
    if not ds:
        raise HTTPException(status_code=404, detail="No active dataset")
    class_lookup = {c.id: c.name for c in db.query(DiseaseClass).filter(DiseaseClass.dataset_id == ds.id).all()}
    imgs = db.query(DatasetImage).filter(DatasetImage.dataset_id == ds.id).order_by(DatasetImage.id).all()
    buf = io.StringIO()
    buf.write("\ufeff")
    writer = csv.writer(buf)
    writer.writerow(["ID", "Filename", "Class", "Split", "Width", "Height", "Size (Bytes)", "Corrupted", "Duplicate", "Has Label", "Annotation Source", "SHA256"])
    for img in imgs:
        writer.writerow([
            img.id, img.filename, class_lookup.get(img.class_id, "Unknown"), img.split,
            img.width, img.height, img.file_size_bytes, img.is_corrupted, img.is_duplicate,
            img.has_label, img.annotation_source, img.file_hash,
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue().encode("utf-8")]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=rubbervision_dataset_images.csv"},
    )


@router.get("/datasets/active/export-excel")
def export_dataset_excel(db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.is_active == True).first()
    if not ds:
        raise HTTPException(status_code=404, detail="No active dataset")
    classes = db.query(DiseaseClass).filter(DiseaseClass.dataset_id == ds.id).order_by(DiseaseClass.class_index).all()
    class_lookup = {c.id: c.name for c in classes}
    imgs = db.query(DatasetImage).filter(DatasetImage.dataset_id == ds.id).order_by(DatasetImage.id).all()

    df_classes = pd.DataFrame([
        {
            "Class Index": c.class_index,
            "Class Name": c.name,
            "Display Name": c.display_name,
            "Scientific Name": c.scientific_name,
            "Is Healthy": c.is_healthy,
            "Image Count": c.image_count,
        }
        for c in classes
    ])
    df_imgs = pd.DataFrame([
        {
            "ID": img.id,
            "Filename": img.filename,
            "Class": class_lookup.get(img.class_id, "Unknown"),
            "Split": img.split,
            "Width": img.width,
            "Height": img.height,
            "Size (Bytes)": img.file_size_bytes,
            "Corrupted": img.is_corrupted,
            "Duplicate": img.is_duplicate,
            "Has Label": img.has_label,
            "Annotation Source": img.annotation_source,
            "SHA256": img.file_hash,
        }
        for img in imgs
    ])
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        df_classes.to_excel(writer, index=False, sheet_name="Class Summary")
        df_imgs.to_excel(writer, index=False, sheet_name="Image Inventory")
    out.seek(0)
    return StreamingResponse(
        out,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment; filename=rubbervision_dataset_report.xlsx"},
    )


@router.get("/analytics/export-excel")
def export_analytics_excel(db: Session = Depends(get_db)):
    data = get_full_analytics(db)
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        pd.DataFrame(data["dataset"].get("class_distribution", [])).to_excel(writer, index=False, sheet_name="Dataset Classes")
        pd.DataFrame(data["dataset"].get("split_distribution", [])).to_excel(writer, index=False, sheet_name="Dataset Splits")
        if data["yolo"].get("trained"):
            pd.DataFrame(data["yolo"].get("history", [])).to_excel(writer, index=False, sheet_name="YOLO History")
        if data["random_forest"].get("trained"):
            pd.DataFrame(data["random_forest"].get("feature_importance", [])).to_excel(writer, index=False, sheet_name="RF Feature Importance")
        pd.DataFrame([data["comparison"]]).to_excel(writer, index=False, sheet_name="Model Comparison")
    out.seek(0)
    return StreamingResponse(
        out,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment; filename=rubbervision_analytics_report.xlsx"},
    )


@router.get("/scans/{scan_uid}")
def get_scan_detail(scan_uid: str, db: Session = Depends(get_db)):
    s = db.query(ScanRecord).filter(ScanRecord.scan_uid == scan_uid).first()
    if not s:
        raise HTTPException(status_code=404, detail="Scan not found")

    treatment_target = s.rf_disease if s.final_disease.startswith("Uncertain") else s.final_disease
    treatment = get_treatment_info(treatment_target)

    # Disease progression only if repeated scans exist for the same project
    progression = []
    if s.project_id:
        series = (
            db.query(ScanRecord)
            .filter(ScanRecord.project_id == s.project_id)
            .order_by(ScanRecord.created_at.asc())
            .all()
        )
        if len(series) >= 2:
            progression = [
                {
                    "scan_uid": item.scan_uid,
                    "date": item.created_at.isoformat() if item.created_at else None,
                    "severity_score": item.severity_score,
                    "final_disease": item.final_disease,
                }
                for item in series
            ]

    return {
        "id": s.id,
        "scan_uid": s.scan_uid,
        "plant_name": s.plant_name,
        "project_id": s.project_id,
        "original_image": s.original_image_path,
        "detection_image": s.detection_image_path,
        "yolo_disease": s.yolo_disease,
        "yolo_confidence": s.yolo_confidence,
        "yolo_boxes": json.loads(s.yolo_boxes_json or "[]"),
        "detected_regions_count": s.detected_regions_count,
        "rf_disease": s.rf_disease,
        "rf_probability": s.rf_probability,
        "rf_probabilities": json.loads(s.rf_probabilities_json or "{}"),
        "final_disease": s.final_disease,
        "models_agree": s.models_agree,
        "needs_review": s.needs_review,
        "severity_score": s.severity_score,
        "severity_level": s.severity_level,
        "leaf_area_px": s.leaf_area_px,
        "lesion_area_px": s.lesion_area_px,
        "diagnosis_summary": s.diagnosis_summary,
        "processing_time_ms": s.processing_time_ms,
        "notes": s.notes,
        "treatment": treatment,
        "progression": progression,
        "created_at": s.created_at.isoformat() if s.created_at else None,
    }


@router.delete("/scans/{scan_id}")
def delete_scan(scan_id: int, db: Session = Depends(get_db)):
    s = db.query(ScanRecord).filter(ScanRecord.id == scan_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="Scan not found")
    db.delete(s)
    db.commit()
    return {"message": "Scan deleted"}


@router.get("/analytics")
def api_analytics(db: Session = Depends(get_db)):
    return get_full_analytics(db)


@router.get("/treatments")
def api_treatments():
    return {"diseases": DISEASE_KNOWLEDGE_BASE}


@router.get("/projects")
def list_projects(db: Session = Depends(get_db)):
    projects = db.query(Project).order_by(Project.created_at.desc()).all()
    out = []
    for p in projects:
        scan_cnt = db.query(ScanRecord).filter(ScanRecord.project_id == p.id).count()
        out.append({
            "id": p.id,
            "name": p.name,
            "location": p.location,
            "tree_count": p.tree_count,
            "clone_variety": p.clone_variety,
            "description": p.description,
            "scan_count": scan_cnt,
            "created_at": p.created_at.isoformat() if p.created_at else None,
        })
    return {"projects": out}


@router.post("/projects")
def create_project(req: ProjectReq, db: Session = Depends(get_db)):
    p = Project(**req.model_dump())
    db.add(p)
    db.commit()
    db.refresh(p)
    return {"id": p.id, "name": p.name}


@router.delete("/projects/{project_id}")
def delete_project(project_id: int, db: Session = Depends(get_db)):
    p = db.query(Project).filter(Project.id == project_id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Project not found")
    db.delete(p)
    db.commit()
    return {"message": "Project deleted"}


@router.get("/notifications")
def list_notifications(db: Session = Depends(get_db)):
    items = db.query(Notification).order_by(Notification.created_at.desc()).limit(30).all()
    return {
        "unread_count": sum(1 for n in items if not n.is_read),
        "notifications": [
            {
                "id": n.id,
                "title": n.title,
                "message": n.message,
                "level": n.level,
                "is_read": n.is_read,
                "created_at": n.created_at.isoformat() if n.created_at else None,
            }
            for n in items
        ],
    }


@router.post("/notifications/read-all")
def mark_notifications_read(db: Session = Depends(get_db)):
    db.query(Notification).update({Notification.is_read: True})
    db.commit()
    return {"message": "All notifications marked as read"}


@router.get("/settings")
def get_settings(db: Session = Depends(get_db)):
    rows = db.query(AppSetting).all()
    data = {r.key: r.value for r in rows}
    defaults = {
        "default_confidence_threshold": "0.25",
        "default_plant_name": "Hevea brasiliensis (Rubber Tree)",
        "agronomist_name": "Dr. Ardiansyah (Plant Pathologist)",
        "agronomist_role": "Rubber Plantation Diagnostics Lead",
        "agronomist_station": "RubberVision Research Lab",
    }
    defaults.update(data)
    return {"settings": defaults}


@router.put("/settings")
def update_settings(req: SettingsReq, db: Session = Depends(get_db)):
    for k, v in req.settings.items():
        existing = db.query(AppSetting).filter(AppSetting.key == k).first()
        if existing:
            existing.value = str(v)
        else:
            db.add(AppSetting(key=k, value=str(v)))
    db.commit()
    return {"message": "Settings saved"}
