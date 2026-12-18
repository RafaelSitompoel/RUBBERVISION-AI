import json
import pickle
from datetime import datetime, timezone
from typing import Dict, Any, List
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from config import MODELS_DIR, PLOTS_DIR
from database.db import SessionLocal
from database.models import Dataset, DiseaseClass, DatasetImage, AIModel, TrainingRun, Notification
from feature_extraction.extractor import extract_image_features, FEATURE_NAMES


def run_rf_training(
    run_id: int,
    dataset_id: int,
    n_estimators: int = 200,
    max_depth: int = 20,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    random_state: int = 42,
    cv_folds: int = 5,
) -> Dict[str, Any]:
    db = SessionLocal()
    try:
        run = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
        ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
        if not ds:
            raise ValueError("Dataset not found")

        classes = db.query(DiseaseClass).filter(DiseaseClass.dataset_id == dataset_id).order_by(DiseaseClass.class_index).all()
        if len(classes) < 2:
            raise ValueError("At least 2 disease classes are required for Random Forest classification.")
        class_names = [c.name for c in classes]
        class_id_to_idx = {c.id: c.class_index for c in classes}

        images = (
            db.query(DatasetImage)
            .filter(
                DatasetImage.dataset_id == dataset_id,
                DatasetImage.is_corrupted == False,
                DatasetImage.is_duplicate == False,
                DatasetImage.class_id != None,
            )
            .all()
        )
        if len(images) < 10:
            raise ValueError("Not enough valid images to train Random Forest.")

        run.status = "running"
        run.total_epochs = len(images)
        run.current_epoch = 0
        run.progress = 2.0
        run.message = f"Extracting 80 CV features (HSV, RGB, LBP, GLCM) from {len(images)} images..."
        db.commit()

        X_train, y_train = [], []
        X_eval, y_eval = [], []

        for idx, img_rec in enumerate(images, start=1):
            img_bgr = cv2.imread(img_rec.filepath)
            if img_bgr is None:
                continue
            feats = extract_image_features(img_bgr)
            label_idx = class_id_to_idx[img_rec.class_id]
            if img_rec.split in ("test", "val"):
                X_eval.append(feats)
                y_eval.append(label_idx)
            else:
                X_train.append(feats)
                y_train.append(label_idx)

            if idx % 25 == 0 or idx == len(images):
                run.current_epoch = idx
                run.progress = round(5.0 + (idx / len(images)) * 55.0, 1)
                run.message = f"Feature extraction: {idx}/{len(images)} images processed"
                db.commit()

        X_train_np = np.array(X_train, dtype=np.float64)
        y_train_np = np.array(y_train, dtype=np.int64)
        X_eval_np = np.array(X_eval, dtype=np.float64)
        y_eval_np = np.array(y_eval, dtype=np.int64)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_np)
        X_eval_scaled = scaler.transform(X_eval_np)

        run.progress = 68.0
        run.message = f"Running {cv_folds}-fold Stratified Cross-Validation..."
        db.commit()

        effective_max_depth = None if max_depth <= 0 else max_depth
        rf_cv = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=effective_max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1,
        )
        min_class_count = int(np.bincount(y_train_np).min())
        actual_folds = max(2, min(cv_folds, min_class_count))
        skf = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(rf_cv, X_train_scaled, y_train_np, cv=skf, scoring="accuracy")

        run.progress = 82.0
        run.message = f"Fitting RandomForestClassifier ({n_estimators} trees)..."
        db.commit()

        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=effective_max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1,
        )
        rf.fit(X_train_scaled, y_train_np)

        y_pred = rf.predict(X_eval_scaled)
        acc = round(float(accuracy_score(y_eval_np, y_pred)), 4)
        prec = round(float(precision_score(y_eval_np, y_pred, average="weighted", zero_division=0)), 4)
        rec = round(float(recall_score(y_eval_np, y_pred, average="weighted", zero_division=0)), 4)
        f1 = round(float(f1_score(y_eval_np, y_pred, average="weighted", zero_division=0)), 4)
        cm = confusion_matrix(y_eval_np, y_pred, labels=list(range(len(class_names))))
        report = classification_report(
            y_eval_np, y_pred, labels=list(range(len(class_names))), target_names=class_names, output_dict=True, zero_division=0
        )

        # Feature importance
        importances = rf.feature_importances_
        feat_imp = sorted(
            [{"feature": FEATURE_NAMES[i], "importance": round(float(importances[i]), 6)} for i in range(len(FEATURE_NAMES))],
            key=lambda x: x["importance"],
            reverse=True,
        )

        # Generate Matplotlib/Seaborn plots
        plots = {}
        # 1. Confusion Matrix
        fig, ax = plt.subplots(figsize=(7, 5.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_title("Random Forest Confusion Matrix (Val+Test)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        plt.tight_layout()
        cm_path = PLOTS_DIR / "rf_confusion_matrix.png"
        fig.savefig(cm_path, dpi=140)
        plt.close(fig)
        plots["confusion_matrix"] = "/storage/plots/rf_confusion_matrix.png"

        # 2. Top 15 Feature Importances
        top15 = feat_imp[:15][::-1]
        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.barh([x["feature"] for x in top15], [x["importance"] for x in top15], color="#22c55e")
        ax.set_title("Random Forest Top 15 Feature Importances")
        ax.set_xlabel("Gini Importance")
        plt.tight_layout()
        fi_path = PLOTS_DIR / "rf_feature_importance.png"
        fig.savefig(fi_path, dpi=140)
        plt.close(fig)
        plots["feature_importance"] = "/storage/plots/rf_feature_importance.png"

        # Save model + scaler
        rf_path = MODELS_DIR / "random_forest.pkl"
        scaler_path = MODELS_DIR / "feature_scaler.pkl"
        with open(rf_path, "wb") as f:
            pickle.dump({"model": rf, "class_names": class_names}, f)
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)

        metrics_payload = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "cv_folds": actual_folds,
            "cv_scores": [round(float(s), 4) for s in cv_scores],
            "cv_mean": round(float(cv_scores.mean()), 4),
            "cv_std": round(float(cv_scores.std()), 4),
            "n_estimators": n_estimators,
            "max_depth": effective_max_depth,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
            "random_state": random_state,
            "train_samples": int(len(X_train_np)),
            "eval_samples": int(len(X_eval_np)),
            "confusion_matrix": cm.tolist(),
            "class_names": class_names,
            "classification_report": report,
            "feature_importance": feat_imp[:25],
            "plots": plots,
        }

        (MODELS_DIR / "rf_metadata.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

        version_str = f"v1.{run_id}"
        db.query(AIModel).filter(AIModel.model_type == "random_forest").update({AIModel.is_active: False})
        model_rec = AIModel(
            model_type="random_forest",
            name="RandomForestClassifier (80 CV Features)",
            version=version_str,
            training_date=datetime.now(timezone.utc),
            dataset_id=ds.id,
            dataset_name=ds.name,
            status="Trained",
            metrics_json=json.dumps(metrics_payload),
            config_json=json.dumps({
                "n_estimators": n_estimators,
                "max_depth": effective_max_depth,
                "min_samples_split": min_samples_split,
                "min_samples_leaf": min_samples_leaf,
                "random_state": random_state,
                "cv_folds": actual_folds,
            }),
            file_path=str(rf_path),
            file_size_bytes=rf_path.stat().st_size,
            is_active=True,
        )
        db.add(model_rec)

        run.status = "completed"
        run.progress = 100.0
        run.current_epoch = len(images)
        run.message = f"Random Forest trained! Accuracy={acc:.4f}, F1={f1:.4f}, CV Mean={cv_scores.mean():.4f}"
        run.metrics_json = json.dumps(metrics_payload)
        run.finished_at = datetime.now(timezone.utc)

        db.add(Notification(
            title="Random Forest Training Completed",
            message=f"Model {version_str} trained on {ds.name}. Test Accuracy: {acc:.4f}, F1: {f1:.4f}.",
            level="success",
        ))
        db.commit()
        return metrics_payload

    except Exception as exc:
        run = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
        if run:
            run.status = "failed"
            run.message = f"Random Forest training failed: {str(exc)}"
            run.finished_at = datetime.now(timezone.utc)
        db.add(Notification(
            title="Random Forest Training Failed",
            message=str(exc),
            level="error",
        ))
        db.commit()
        raise
    finally:
        db.close()
