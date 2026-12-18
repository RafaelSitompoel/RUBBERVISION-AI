import json
import pickle
import time
import uuid
from pathlib import Path
from typing import Dict, Any, List, Optional
import cv2
import numpy as np
from ultralytics import YOLO

from config import MODELS_DIR, SCANS_DIR, DETECTIONS_DIR
from database.models import ScanRecord, Notification
from feature_extraction.extractor import extract_image_features
from preprocessing.image_ops import segment_leaf_and_lesions
from reports.treatments import get_treatment_info


class DualModelPredictor:
    def __init__(self):
        self._yolo_model: Optional[YOLO] = None
        self._yolo_mtime: float = 0.0
        self._rf_bundle: Optional[Dict[str, Any]] = None
        self._rf_scaler: Any = None
        self._rf_mtime: float = 0.0

    def reload_if_needed(self):
        best_pt = MODELS_DIR / "best.pt"
        if best_pt.exists():
            mtime = best_pt.stat().st_mtime
            if self._yolo_model is None or mtime != self._yolo_mtime:
                self._yolo_model = YOLO(str(best_pt))
                self._yolo_mtime = mtime
        else:
            self._yolo_model = None
            self._yolo_mtime = 0.0

        rf_pkl = MODELS_DIR / "random_forest.pkl"
        scaler_pkl = MODELS_DIR / "feature_scaler.pkl"
        if rf_pkl.exists() and scaler_pkl.exists():
            mtime = rf_pkl.stat().st_mtime
            if self._rf_bundle is None or mtime != self._rf_mtime:
                with open(rf_pkl, "rb") as f:
                    self._rf_bundle = pickle.load(f)
                with open(scaler_pkl, "rb") as f:
                    self._rf_scaler = pickle.load(f)
                self._rf_mtime = mtime
        else:
            self._rf_bundle = None
            self._rf_scaler = None
            self._rf_mtime = 0.0

    def get_status(self) -> Dict[str, bool]:
        self.reload_if_needed()
        return {
            "yolo_ready": self._yolo_model is not None,
            "rf_ready": self._rf_bundle is not None and self._rf_scaler is not None,
        }

    def predict(
        self,
        db,
        image_bytes: bytes,
        original_filename: str,
        plant_name: str = "Hevea brasiliensis (Rubber Tree)",
        project_id: Optional[int] = None,
        conf_threshold: float = 0.25,
        notes: str = "",
    ) -> Dict[str, Any]:
        self.reload_if_needed()
        if self._yolo_model is None and self._rf_bundle is None:
            raise RuntimeError("Neither YOLOv8 nor Random Forest model is trained yet. Please train at least one model first.")

        t_start = time.perf_counter()
        scan_uid = uuid.uuid4().hex[:12].upper()
        ext = Path(original_filename).suffix.lower() or ".jpg"
        if ext not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            ext = ".jpg"

        orig_path = SCANS_DIR / f"{scan_uid}{ext}"
        orig_path.write_bytes(image_bytes)

        img_bgr = cv2.imread(str(orig_path))
        if img_bgr is None:
            orig_path.unlink(missing_ok=True)
            raise ValueError("Uploaded file is not a valid readable image.")

        h_img, w_img = img_bgr.shape[:2]

        # 1. Leaf & Lesion Segmentation for Severity Calculation
        seg = segment_leaf_and_lesions(img_bgr)
        leaf_area_px = seg["leaf_area_px"]
        lesion_area_px = seg["lesion_area_px"]
        severity_score = seg["severity_pct"]

        # 2. YOLOv8 Object Detection
        yolo_boxes: List[Dict[str, Any]] = []
        yolo_disease = "Not Trained"
        yolo_confidence = 0.0
        yolo_time_ms = 0.0
        annotated_img = img_bgr.copy()

        if self._yolo_model is not None:
            t_y0 = time.perf_counter()
            results = self._yolo_model.predict(source=img_bgr, conf=conf_threshold, verbose=False)
            yolo_time_ms = round((time.perf_counter() - t_y0) * 1000.0, 2)
            res = results[0]
            names = res.names

            class_conf_totals: Dict[str, List[float]] = {}
            if res.boxes is not None and len(res.boxes) > 0:
                for box in res.boxes:
                    xyxy = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    cname = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                    yolo_boxes.append({
                        "class_id": cls_id,
                        "class_name": cname,
                        "confidence": round(conf, 4),
                        "x1": round(xyxy[0], 1),
                        "y1": round(xyxy[1], 1),
                        "x2": round(xyxy[2], 1),
                        "y2": round(xyxy[3], 1),
                    })
                    class_conf_totals.setdefault(cname, []).append(conf)

                    # Draw detection box on annotated image
                    is_healthy_cls = "NO DISEASE" in cname.upper() or "HEALTHY" in cname.upper()
                    color = (34, 197, 94) if is_healthy_cls else (59, 130, 246) if "ALGAL" in cname.upper() else (38, 120, 245)
                    if not is_healthy_cls:
                        color = (60, 76, 231)  # BGR reddish-orange for diseased regions
                    p1 = (int(xyxy[0]), int(xyxy[1]))
                    p2 = (int(xyxy[2]), int(xyxy[3]))
                    cv2.rectangle(annotated_img, p1, p2, color, 2)
                    label_txt = f"{cname} {conf * 100:.1f}%"
                    (tw, th), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                    cv2.rectangle(annotated_img, (p1[0], max(0, p1[1] - th - 8)), (p1[0] + tw + 8, p1[1]), color, -1)
                    cv2.putText(annotated_img, label_txt, (p1[0] + 4, max(th + 2, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

                # Dominant YOLO prediction weighted by confidence sum
                best_cls = max(class_conf_totals.items(), key=lambda kv: sum(kv[1]))
                yolo_disease = best_cls[0]
                yolo_confidence = round(max(best_cls[1]), 4)
            else:
                yolo_disease = "No Detection"
                yolo_confidence = 0.0

        det_path = DETECTIONS_DIR / f"{scan_uid}_det.jpg"
        cv2.imwrite(str(det_path), annotated_img)

        # 3. Random Forest Classification
        rf_disease = "Not Trained"
        rf_probability = 0.0
        rf_probabilities: Dict[str, float] = {}
        rf_time_ms = 0.0

        if self._rf_bundle is not None and self._rf_scaler is not None:
            t_r0 = time.perf_counter()
            feats = extract_image_features(img_bgr).reshape(1, -1)
            feats_scaled = self._rf_scaler.transform(feats)
            rf_model = self._rf_bundle["model"]
            class_names = self._rf_bundle["class_names"]
            probs = rf_model.predict_proba(feats_scaled)[0]
            rf_time_ms = round((time.perf_counter() - t_r0) * 1000.0, 2)

            for i, cname in enumerate(class_names):
                rf_probabilities[cname] = round(float(probs[i]), 4)
            best_idx = int(np.argmax(probs))
            rf_disease = class_names[best_idx]
            rf_probability = round(float(probs[best_idx]), 4)

        # 4. Dual-Model Decision Logic
        yolo_norm = yolo_disease.strip().upper()
        rf_norm = rf_disease.strip().upper()

        if self._yolo_model is not None and self._rf_bundle is not None:
            if yolo_disease == "No Detection":
                models_agree = False
                needs_review = True
                final_disease = f"{rf_disease} (RF Only - YOLO No Box)"
                diagnosis_summary = (
                    f"YOLOv8 did not detect bounding boxes above confidence {conf_threshold:.2f}, "
                    f"while Random Forest classified the leaf as {rf_disease} ({rf_probability*100:.1f}% probability). "
                    f"Further manual inspection is recommended."
                )
            elif yolo_norm == rf_norm:
                models_agree = True
                low_conf = (yolo_confidence < 0.35 and rf_probability < 0.45)
                needs_review = low_conf
                final_disease = rf_disease
                if low_conf:
                    diagnosis_summary = (
                        f"Both models point to {final_disease}, but confidence is low "
                        f"(YOLO: {yolo_confidence*100:.1f}%, RF: {rf_probability*100:.1f}%). Needs further inspection."
                    )
                else:
                    diagnosis_summary = (
                        f"Dual-AI consensus confirmed: {final_disease}. "
                        f"YOLOv8 detected {len(yolo_boxes)} region(s) (max conf {yolo_confidence*100:.1f}%) "
                        f"and Random Forest probability is {rf_probability*100:.1f}%."
                    )
            else:
                models_agree = False
                needs_review = True
                final_disease = "Uncertain - Model Disagreement"
                diagnosis_summary = (
                    f"Model disagreement detected: YOLOv8 predicted '{yolo_disease}' ({yolo_confidence*100:.1f}% conf) "
                    f"whereas Random Forest predicted '{rf_disease}' ({rf_probability*100:.1f}% prob). "
                    f"Status flagged for specialist review."
                )
        elif self._yolo_model is not None:
            models_agree = False
            needs_review = True
            final_disease = yolo_disease
            diagnosis_summary = f"YOLOv8 only ({yolo_confidence*100:.1f}%). Random Forest model is not trained yet."
        else:
            models_agree = False
            needs_review = True
            final_disease = rf_disease
            diagnosis_summary = f"Random Forest only ({rf_probability*100:.1f}%). YOLOv8 model is not trained yet."

        # Severity level classification from actual lesion-to-leaf pixel ratio
        if "NO DISEASE" in final_disease.upper() or "HEALTHY" in final_disease.upper():
            severity_level = "Healthy (0%)" if severity_score < 2.0 else "Minimal"
        elif severity_score < 10.0:
            severity_level = "Mild"
        elif severity_score < 30.0:
            severity_level = "Moderate"
        elif severity_score < 60.0:
            severity_level = "Severe"
        else:
            severity_level = "Critical"

        total_time_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        scan = ScanRecord(
            scan_uid=scan_uid,
            plant_name=plant_name,
            project_id=project_id,
            original_image_path=f"/storage/scans/{orig_path.name}",
            detection_image_path=f"/storage/detections/{det_path.name}",
            yolo_disease=yolo_disease,
            yolo_confidence=yolo_confidence,
            yolo_boxes_json=json.dumps(yolo_boxes),
            detected_regions_count=len(yolo_boxes),
            rf_disease=rf_disease,
            rf_probability=rf_probability,
            rf_probabilities_json=json.dumps(rf_probabilities),
            final_disease=final_disease,
            models_agree=models_agree,
            needs_review=needs_review,
            severity_score=severity_score,
            severity_level=severity_level,
            leaf_area_px=leaf_area_px,
            lesion_area_px=lesion_area_px,
            diagnosis_summary=diagnosis_summary,
            processing_time_ms=total_time_ms,
            notes=notes,
        )
        db.add(scan)
        db.add(Notification(
            title=f"Scan {scan_uid}: {final_disease}",
            message=diagnosis_summary,
            level="warning" if needs_review else "success",
        ))
        db.commit()
        db.refresh(scan)

        treatment_target = rf_disease if final_disease.startswith("Uncertain") else final_disease
        treatment = get_treatment_info(treatment_target)

        return {
            "id": scan.id,
            "scan_uid": scan.scan_uid,
            "plant_name": scan.plant_name,
            "project_id": scan.project_id,
            "original_image": scan.original_image_path,
            "detection_image": scan.detection_image_path,
            "image_width": w_img,
            "image_height": h_img,
            "yolo_disease": yolo_disease,
            "yolo_confidence": yolo_confidence,
            "yolo_boxes": yolo_boxes,
            "detected_regions_count": len(yolo_boxes),
            "rf_disease": rf_disease,
            "rf_probability": rf_probability,
            "rf_probabilities": rf_probabilities,
            "final_disease": final_disease,
            "models_agree": models_agree,
            "needs_review": needs_review,
            "severity_score": severity_score,
            "severity_level": severity_level,
            "leaf_area_px": leaf_area_px,
            "lesion_area_px": lesion_area_px,
            "diagnosis_summary": diagnosis_summary,
            "processing_time_ms": total_time_ms,
            "yolo_time_ms": yolo_time_ms,
            "rf_time_ms": rf_time_ms,
            "treatment": treatment,
            "created_at": scan.created_at.isoformat() if scan.created_at else None,
        }


predictor = DualModelPredictor()
