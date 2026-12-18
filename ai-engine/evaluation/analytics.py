import json
from collections import Counter
from typing import Dict, Any
from sqlalchemy.orm import Session

from config import MODELS_DIR
from database.models import Dataset, DiseaseClass, DatasetImage, AIModel, ScanRecord


def get_full_analytics(db: Session) -> Dict[str, Any]:
    ds = db.query(Dataset).filter(Dataset.is_active == True).first()

    # 1. Dataset analytics
    dataset_stats: Dict[str, Any] = {
        "available": ds is not None,
        "name": ds.name if ds else "No Dataset Loaded",
        "status": ds.status if ds else "Empty",
        "total_images": ds.total_images if ds else 0,
        "total_classes": ds.total_classes if ds else 0,
        "train_count": ds.train_count if ds else 0,
        "val_count": ds.val_count if ds else 0,
        "test_count": ds.test_count if ds else 0,
        "corrupted_count": ds.corrupted_count if ds else 0,
        "duplicate_count": ds.duplicate_count if ds else 0,
        "missing_labels_count": ds.missing_labels_count if ds else 0,
        "class_distribution": [],
        "split_distribution": [],
        "healthy_vs_diseased": {"Healthy": 0, "Diseased": 0},
        "resolution_distribution": [],
        "source_distribution": [],
        "imbalance_ratio": 0.0,
    }

    if ds:
        classes = db.query(DiseaseClass).filter(DiseaseClass.dataset_id == ds.id).order_by(DiseaseClass.class_index).all()
        counts = [c.image_count for c in classes]
        max_c = max(counts) if counts else 0
        min_c = min(counts) if counts else 0
        imbalance = round(max_c / max(1, min_c), 2) if counts else 0.0

        healthy_cnt = sum(c.image_count for c in classes if c.is_healthy)
        diseased_cnt = sum(c.image_count for c in classes if not c.is_healthy)

        dataset_stats["class_distribution"] = [
            {
                "name": c.name,
                "display_name": c.display_name,
                "count": c.image_count,
                "is_healthy": c.is_healthy,
                "percentage": round((c.image_count / max(1, ds.total_images)) * 100.0, 2),
            }
            for c in classes
        ]
        dataset_stats["split_distribution"] = [
            {"split": "Train", "count": ds.train_count},
            {"split": "Validation", "count": ds.val_count},
            {"split": "Test", "count": ds.test_count},
        ]
        dataset_stats["healthy_vs_diseased"] = {"Healthy": healthy_cnt, "Diseased": diseased_cnt}
        dataset_stats["imbalance_ratio"] = imbalance
        dataset_stats["source_distribution"] = [
            {"source": ds.source_url or "Local Import", "count": ds.total_images, "license": ds.license}
        ]

        # Image resolution buckets
        imgs = (
            db.query(DatasetImage.width, DatasetImage.height)
            .filter(DatasetImage.dataset_id == ds.id, DatasetImage.is_corrupted == False, DatasetImage.is_duplicate == False)
            .all()
        )
        res_counter = Counter(f"{w}x{h}" for w, h in imgs)
        dataset_stats["resolution_distribution"] = [
            {"resolution": k, "count": v} for k, v in res_counter.most_common(10)
        ]

    # 2. YOLO analytics
    yolo_meta_path = MODELS_DIR / "yolo_metadata.json"
    yolo_model_rec = db.query(AIModel).filter(AIModel.model_type == "yolo", AIModel.is_active == True).first()
    yolo_stats: Dict[str, Any] = {
        "trained": False,
        "status": "Not Trained",
    }
    if yolo_meta_path.exists():
        yolo_data = json.loads(yolo_meta_path.read_text(encoding="utf-8"))
        yolo_stats = {
            "trained": True,
            "status": "Trained",
            "version": yolo_model_rec.version if yolo_model_rec else "v1",
            **yolo_data,
        }

    # 3. Random Forest analytics
    rf_meta_path = MODELS_DIR / "rf_metadata.json"
    rf_model_rec = db.query(AIModel).filter(AIModel.model_type == "random_forest", AIModel.is_active == True).first()
    rf_stats: Dict[str, Any] = {
        "trained": False,
        "status": "Not Trained",
    }
    if rf_meta_path.exists():
        rf_data = json.loads(rf_meta_path.read_text(encoding="utf-8"))
        rf_stats = {
            "trained": True,
            "status": "Trained",
            "version": rf_model_rec.version if rf_model_rec else "v1",
            **rf_data,
        }

    # 4. Model comparison & scan inference timings
    scans = db.query(ScanRecord).order_by(ScanRecord.created_at.desc()).limit(50).all()
    avg_proc_ms = round(sum(s.processing_time_ms for s in scans) / len(scans), 2) if scans else 0.0

    comparison = {
        "yolo_mAP50": yolo_stats.get("mAP50", 0.0) if yolo_stats.get("trained") else None,
        "yolo_precision": yolo_stats.get("precision", 0.0) if yolo_stats.get("trained") else None,
        "yolo_recall": yolo_stats.get("recall", 0.0) if yolo_stats.get("trained") else None,
        "rf_accuracy": rf_stats.get("accuracy", 0.0) if rf_stats.get("trained") else None,
        "rf_precision": rf_stats.get("precision", 0.0) if rf_stats.get("trained") else None,
        "rf_recall": rf_stats.get("recall", 0.0) if rf_stats.get("trained") else None,
        "rf_f1": rf_stats.get("f1_score", 0.0) if rf_stats.get("trained") else None,
        "avg_scan_processing_ms": avg_proc_ms,
        "total_scans_measured": len(scans),
    }

    return {
        "dataset": dataset_stats,
        "yolo": yolo_stats,
        "random_forest": rf_stats,
        "comparison": comparison,
    }
