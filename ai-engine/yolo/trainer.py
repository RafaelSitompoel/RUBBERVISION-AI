import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd
import torch
from ultralytics import YOLO

from config import MODELS_DIR, PLOTS_DIR
from database.db import SessionLocal
from database.models import Dataset, AIModel, TrainingRun, Notification


def _resolve_device(device_pref: str) -> str:
    if device_pref == "cpu":
        return "cpu"
    if device_pref == "cuda":
        return "0" if torch.cuda.is_available() else "cpu"
    return "0" if torch.cuda.is_available() else "cpu"


def run_yolo_training(
    run_id: int,
    dataset_id: int,
    epochs: int = 15,
    batch_size: int = 8,
    imgsz: int = 416,
    lr0: float = 0.01,
    optimizer: str = "auto",
    device_pref: str = "auto",
    base_weights: str = "yolov8n.pt",
) -> Dict[str, Any]:
    db = SessionLocal()
    try:
        run = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
        ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
        if not ds:
            raise ValueError("Dataset not found")

        ds_meta = json.loads(ds.metadata_json or "{}")
        data_yaml = Path(ds_meta.get("yolo_yaml", ""))
        if not data_yaml.exists():
            raise ValueError(f"YOLO data.yaml not found at {data_yaml}")

        device = _resolve_device(device_pref)
        run.status = "running"
        run.total_epochs = epochs
        run.current_epoch = 0
        run.progress = 2.0
        run.message = f"Initializing YOLOv8 ({base_weights}) on device={device}..."
        db.commit()

        logs = []
        project_dir = MODELS_DIR / "yolo_runs"
        exp_name = f"run_{run_id}"

        model = YOLO(base_weights)

        def on_fit_epoch_end(trainer):
            epoch_idx = trainer.epoch + 1
            metrics = trainer.metrics or {}
            raw_losses = getattr(trainer, "loss_items", None)
            if isinstance(raw_losses, dict):
                box_l = float(raw_losses.get("train/box_loss", raw_losses.get("box_loss", 0.0)))
                cls_l = float(raw_losses.get("train/cls_loss", raw_losses.get("cls_loss", 0.0)))
                dfl_l = float(raw_losses.get("train/dfl_loss", raw_losses.get("dfl_loss", 0.0)))
            elif raw_losses is not None and hasattr(raw_losses, "tolist"):
                li = raw_losses.tolist()
                box_l = float(li[0]) if len(li) > 0 else 0.0
                cls_l = float(li[1]) if len(li) > 1 else 0.0
                dfl_l = float(li[2]) if len(li) > 2 else 0.0
            else:
                box_l = cls_l = dfl_l = 0.0
            entry = {
                "epoch": epoch_idx,
                "train_box_loss": round(box_l, 5),
                "train_cls_loss": round(cls_l, 5),
                "train_dfl_loss": round(dfl_l, 5),
                "precision": round(float(metrics.get("metrics/precision(B)", 0.0)), 5),
                "recall": round(float(metrics.get("metrics/recall(B)", 0.0)), 5),
                "mAP50": round(float(metrics.get("metrics/mAP50(B)", 0.0)), 5),
                "mAP50_95": round(float(metrics.get("metrics/mAP50-95(B)", 0.0)), 5),
            }
            logs.append(entry)
            s = SessionLocal()
            try:
                r = s.query(TrainingRun).filter(TrainingRun.id == run_id).first()
                if r:
                    r.current_epoch = epoch_idx
                    r.progress = round(min(92.0, (epoch_idx / max(1, epochs)) * 90.0), 1)
                    r.message = f"Epoch {epoch_idx}/{epochs} - mAP50: {entry['mAP50']:.4f}, P: {entry['precision']:.4f}, R: {entry['recall']:.4f}"
                    r.logs_json = json.dumps(logs)
                    s.commit()
            finally:
                s.close()

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

        model.train(
            data=str(data_yaml),
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            lr0=lr0,
            optimizer=optimizer,
            device=device,
            project=str(project_dir),
            name=exp_name,
            exist_ok=True,
            verbose=False,
            plots=True,
            workers=0,
        )

        run_dir = project_dir / exp_name
        best_pt_src = run_dir / "weights" / "best.pt"
        if not best_pt_src.exists():
            best_pt_src = run_dir / "weights" / "last.pt"
        best_pt_dst = MODELS_DIR / "best.pt"
        shutil.copy2(best_pt_src, best_pt_dst)

        # Evaluate best.pt on validation/test split
        run.progress = 95.0
        run.message = "Evaluating best.pt on test split..."
        db.commit()

        best_model = YOLO(str(best_pt_dst))
        test_split = "test" if ds.test_count > 0 else "val"
        val_res = best_model.val(data=str(data_yaml), split=test_split, imgsz=imgsz, device=device, verbose=False, plots=True, workers=0)

        results_csv = run_dir / "results.csv"
        history_rows = []
        if results_csv.exists():
            shutil.copy2(results_csv, MODELS_DIR / "yolo_results.csv")
            df = pd.read_csv(results_csv)
            df.columns = [c.strip() for c in df.columns]
            for _, row in df.iterrows():
                history_rows.append({
                    "epoch": int(row.get("epoch", 0)) + 1,
                    "train_box_loss": round(float(row.get("train/box_loss", 0.0)), 5),
                    "train_cls_loss": round(float(row.get("train/cls_loss", 0.0)), 5),
                    "val_box_loss": round(float(row.get("val/box_loss", 0.0)), 5),
                    "val_cls_loss": round(float(row.get("val/cls_loss", 0.0)), 5),
                    "precision": round(float(row.get("metrics/precision(B)", 0.0)), 5),
                    "recall": round(float(row.get("metrics/recall(B)", 0.0)), 5),
                    "mAP50": round(float(row.get("metrics/mAP50(B)", 0.0)), 5),
                    "mAP50_95": round(float(row.get("metrics/mAP50-95(B)", 0.0)), 5),
                })

        # Copy Ultralytics plots to PLOTS_DIR
        yolo_plots = {}
        for pname in ("confusion_matrix.png", "BoxPR_curve.png", "PR_curve.png", "BoxF1_curve.png", "F1_curve.png", "results.png"):
            for search_dir in (Path(val_res.save_dir), run_dir):
                cand = search_dir / pname
                if cand.exists():
                    dst_p = PLOTS_DIR / f"yolo_{pname}"
                    shutil.copy2(cand, dst_p)
                    yolo_plots[pname] = f"/storage/plots/yolo_{pname}"
                    break

        precision_val = round(float(val_res.box.mp), 4) if hasattr(val_res, "box") else 0.0
        recall_val = round(float(val_res.box.mr), 4) if hasattr(val_res, "box") else 0.0
        map50_val = round(float(val_res.box.map50), 4) if hasattr(val_res, "box") else 0.0
        map50_95_val = round(float(val_res.box.map), 4) if hasattr(val_res, "box") else 0.0

        # Confusion matrix array if available
        cm_matrix = []
        if hasattr(val_res, "confusion_matrix") and val_res.confusion_matrix is not None:
            cm_matrix = val_res.confusion_matrix.matrix.tolist()

        # Per-class AP50
        per_class_metrics = {}
        if hasattr(val_res, "box") and hasattr(val_res.box, "ap50"):
            names = best_model.names
            for i, ap50 in enumerate(val_res.box.ap50):
                cname = names.get(i, str(i)) if isinstance(names, dict) else str(i)
                per_class_metrics[cname] = {
                    "ap50": round(float(ap50), 4),
                    "ap": round(float(val_res.box.ap[i]), 4) if i < len(val_res.box.ap) else 0.0,
                }

        metrics_payload = {
            "precision": precision_val,
            "recall": recall_val,
            "mAP50": map50_val,
            "mAP50_95": map50_95_val,
            "epochs": epochs,
            "batch_size": batch_size,
            "imgsz": imgsz,
            "lr0": lr0,
            "optimizer": optimizer,
            "device": device,
            "eval_split": test_split,
            "history": history_rows if history_rows else logs,
            "per_class": per_class_metrics,
            "confusion_matrix": cm_matrix,
            "plots": yolo_plots,
            "classes": best_model.names,
        }

        version_str = f"v1.{run_id}"
        (MODELS_DIR / "yolo_metadata.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

        # Register in SQLite AIModel
        db.query(AIModel).filter(AIModel.model_type == "yolo").update({AIModel.is_active: False})
        model_rec = AIModel(
            model_type="yolo",
            name=f"YOLOv8n RubberVision ({base_weights})",
            version=version_str,
            training_date=datetime.now(timezone.utc),
            dataset_id=ds.id,
            dataset_name=ds.name,
            status="Trained",
            metrics_json=json.dumps(metrics_payload),
            config_json=json.dumps({
                "epochs": epochs, "batch_size": batch_size, "imgsz": imgsz,
                "lr0": lr0, "optimizer": optimizer, "device": device, "base_weights": base_weights
            }),
            file_path=str(best_pt_dst),
            file_size_bytes=best_pt_dst.stat().st_size,
            is_active=True,
        )
        db.add(model_rec)

        run.status = "completed"
        run.progress = 100.0
        run.current_epoch = epochs
        run.message = f"Training completed! mAP50={map50_val:.4f}, Precision={precision_val:.4f}, Recall={recall_val:.4f}"
        run.metrics_json = json.dumps(metrics_payload)
        run.finished_at = datetime.now(timezone.utc)

        db.add(Notification(
            title="YOLOv8 Training Completed",
            message=f"Model {version_str} trained on {ds.name} ({epochs} epochs). Test mAP50: {map50_val:.4f}.",
            level="success",
        ))
        db.commit()
        return metrics_payload

    except Exception as exc:
        run = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
        if run:
            run.status = "failed"
            run.message = f"Training failed: {str(exc)}"
            run.finished_at = datetime.now(timezone.utc)
        db.add(Notification(
            title="YOLOv8 Training Failed",
            message=str(exc),
            level="error",
        ))
        db.commit()
        raise
    finally:
        db.close()
