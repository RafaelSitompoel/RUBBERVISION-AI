import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Dict, Any, List, Optional
import cv2
import numpy as np
import yaml
from huggingface_hub import snapshot_download
from sklearn.model_selection import train_test_split
from sqlalchemy.orm import Session

from config import DATASETS_DIR
from database.models import Dataset, DiseaseClass, DatasetImage, Notification
from preprocessing.image_ops import validate_image, segment_leaf_and_lesions
from reports.treatments import get_treatment_info

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Registered real, verifiable public datasets for Hevea brasiliensis leaf diseases
REGISTERED_PUBLIC_DATASETS = {
    "rubber-tree-leaf-disease-ph": {
        "name": "Rubber Tree Leaf Disease PH (Hevea brasiliensis)",
        "hf_repo_id": "dffesalbon/rubber-tree-leaf-disease-ph-labeled",
        "source_url": "https://huggingface.co/datasets/dffesalbon/rubber-tree-leaf-disease-ph-labeled",
        "license": "Public Research Dataset (DOI: 10.57967/hf/7976)",
        "description": "Real field photographs of Hevea brasiliensis leaves across 4 classes: ALGAL SPOT, LEAF SPOT, NO DISEASE, and POWDERY MILDEW.",
    },
}


def download_public_dataset(db: Session, preset_key: str = "rubber-tree-leaf-disease-ph") -> Dict[str, Any]:
    if preset_key not in REGISTERED_PUBLIC_DATASETS:
        raise ValueError(f"Unknown dataset preset: {preset_key}")

    info = REGISTERED_PUBLIC_DATASETS[preset_key]
    target_dir = DATASETS_DIR / preset_key / "raw"
    target_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=info["hf_repo_id"],
        repo_type="dataset",
        local_dir=str(target_dir),
    )

    result = register_and_scan_dataset(
        db=db,
        name=info["name"],
        root_path=target_dir,
        source_url=info["source_url"],
        license_str=info["license"],
        auto_split=True,
        auto_annotate_cv=True,
    )

    db.add(Notification(
        title="Dataset Downloaded & Processed",
        message=f"Successfully downloaded {info['name']} ({result['total_images']} valid images, {result['total_classes']} classes).",
        level="success",
    ))
    db.commit()
    return result


def import_zip_dataset(
    db: Session,
    zip_path: Path,
    dataset_name: str,
    source_url: str = "",
    license_str: str = "User Imported",
) -> Dict[str, Any]:
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in dataset_name).strip("_") or "imported_dataset"
    target_dir = DATASETS_DIR / safe_name / "raw"
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)

    return register_and_scan_dataset(
        db=db,
        name=dataset_name,
        root_path=target_dir,
        source_url=source_url,
        license_str=license_str,
        auto_split=True,
        auto_annotate_cv=True,
    )


def _discover_class_and_files(root_path: Path) -> Dict[str, Any]:
    """
    Supports two real dataset layouts:
    1) Classification folder layout: root/<CLASS_NAME>/*.jpg
    2) YOLO layout: root/data.yaml + images/{train,val,test} + labels/{train,val,test}
    """
    yaml_files = list(root_path.rglob("data.yaml"))
    if yaml_files:
        yaml_path = yaml_files[0]
        base = yaml_path.parent
        with open(yaml_path, "r", encoding="utf-8") as f:
            ydata = yaml.safe_load(f) or {}
        names = ydata.get("names", {})
        if isinstance(names, list):
            class_names = {i: str(n) for i, n in enumerate(names)}
        elif isinstance(names, dict):
            class_names = {int(k): str(v) for k, v in names.items()}
        else:
            class_names = {}

        records = []
        for img_path in base.rglob("*"):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                rel_parts = img_path.relative_to(base).parts
                split = "unassigned"
                for sp in ("train", "val", "valid", "test"):
                    if sp in rel_parts:
                        split = "val" if sp == "valid" else sp
                        break
                # Look for corresponding label .txt
                lbl_candidates = [
                    img_path.with_suffix(".txt"),
                    Path(str(img_path).replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")).with_suffix(".txt"),
                ]
                lbl_path = next((c for c in lbl_candidates if c.exists()), None)
                cls_idx = None
                if lbl_path and lbl_path.exists():
                    lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    if lines:
                        try:
                            cls_idx = int(lines[0].split()[0])
                        except Exception:
                            cls_idx = None
                cls_name = class_names.get(cls_idx, "Unknown") if cls_idx is not None else "Unknown"
                records.append({
                    "filepath": img_path,
                    "class_name": cls_name,
                    "split": split,
                    "label_path": lbl_path,
                })
        return {"layout": "yolo", "class_names": list(class_names.values()), "records": records}

    # Classification folder layout
    records = []
    class_set = set()
    for p in root_path.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            parent_name = p.parent.name
            if parent_name.lower() in ("raw", "images", "train", "val", "test"):
                continue
            class_set.add(parent_name)
            lbl = p.with_suffix(".txt")
            records.append({
                "filepath": p,
                "class_name": parent_name,
                "split": "unassigned",
                "label_path": lbl if lbl.exists() else None,
            })
    return {"layout": "classification", "class_names": sorted(class_set), "records": records}


def validate_yolo_label_file(label_path: Path, num_classes: int) -> tuple[bool, List[Dict[str, Any]]]:
    if not label_path or not label_path.exists():
        return False, []
    try:
        lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        boxes = []
        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                return False, []
            cid = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
            if cid < 0 or (num_classes > 0 and cid >= num_classes):
                return False, []
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                return False, []
            boxes.append({"class_id": cid, "cx": cx, "cy": cy, "w": w, "h": h})
        return len(boxes) > 0, boxes
    except Exception:
        return False, []


def register_and_scan_dataset(
    db: Session,
    name: str,
    root_path: Path,
    source_url: str = "",
    license_str: str = "",
    auto_split: bool = True,
    auto_annotate_cv: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    discovered = _discover_class_and_files(root_path)
    records = discovered["records"]
    class_names = sorted(set(r["class_name"] for r in records if r["class_name"] != "Unknown"))

    # Remove existing dataset with same name if re-scanning
    existing = db.query(Dataset).filter(Dataset.name == name).first()
    if existing:
        db.delete(existing)
        db.commit()

    # Deactivate other datasets so newly scanned becomes active
    db.query(Dataset).update({Dataset.is_active: False})

    ds = Dataset(
        name=name,
        source_url=source_url,
        license=license_str,
        root_path=str(root_path),
        status="Scanning",
        is_active=True,
    )
    db.add(ds)
    db.flush()

    class_map: Dict[str, DiseaseClass] = {}
    for idx, cname in enumerate(class_names):
        tinfo = get_treatment_info(cname)
        dc = DiseaseClass(
            dataset_id=ds.id,
            class_index=idx,
            name=cname,
            display_name=tinfo.get("display_name", cname),
            scientific_name=tinfo.get("scientific_name", "Hevea brasiliensis"),
            image_count=0,
            is_healthy=bool(tinfo.get("is_healthy", False)),
            description=tinfo.get("causes", ""),
        )
        db.add(dc)
        db.flush()
        class_map[cname] = dc

    seen_hashes = set()
    corrupted_count = 0
    duplicate_count = 0
    missing_labels_count = 0
    valid_records: List[DatasetImage] = []

    for rec in records:
        fpath: Path = rec["filepath"]
        cname: str = rec["class_name"]
        dc = class_map.get(cname)

        is_valid, w, h, fsize, sha, dh = validate_image(fpath)
        is_dup = False
        if is_valid:
            if sha in seen_hashes:
                is_dup = True
                duplicate_count += 1
            else:
                seen_hashes.add(sha)
        else:
            corrupted_count += 1

        lbl_path: Optional[Path] = rec.get("label_path")
        has_lbl = bool(lbl_path and lbl_path.exists())
        ann_valid = False
        ann_boxes: List[Dict[str, Any]] = []
        ann_source = "none"

        if has_lbl:
            ann_valid, ann_boxes = validate_yolo_label_file(lbl_path, len(class_names))
            ann_source = "source_yolo" if ann_valid else "invalid_yolo"
        elif is_valid and not is_dup and auto_annotate_cv and dc is not None:
            # Generate verifiable bounding boxes from actual OpenCV leaf/lesion segmentation
            img_bgr = cv2.imread(str(fpath))
            if img_bgr is not None:
                seg = segment_leaf_and_lesions(img_bgr)
                if dc.is_healthy:
                    raw_boxes = seg["leaf_boxes"][:2]
                else:
                    raw_boxes = seg["lesion_boxes"][:8] if seg["lesion_boxes"] else seg["leaf_boxes"][:1]
                if raw_boxes:
                    ann_boxes = [
                        {"class_id": dc.class_index, "cx": b[0], "cy": b[1], "w": b[2], "h": b[3]}
                        for b in raw_boxes
                    ]
                    gen_lbl_path = fpath.with_suffix(".txt")
                    gen_lbl_path.write_text(
                        "\n".join(
                            f"{b['class_id']} {b['cx']:.6f} {b['cy']:.6f} {b['w']:.6f} {b['h']:.6f}"
                            for b in ann_boxes
                        ) + "\n",
                        encoding="utf-8",
                    )
                    lbl_path = gen_lbl_path
                    has_lbl = True
                    ann_valid = True
                    ann_source = "cv_lesion_segmented"

        if not has_lbl:
            missing_labels_count += 1

        dimg = DatasetImage(
            dataset_id=ds.id,
            class_id=dc.id if dc else None,
            filename=fpath.name,
            filepath=str(fpath),
            label_path=str(lbl_path) if lbl_path else "",
            split=rec["split"],
            width=w,
            height=h,
            file_size_bytes=fsize,
            file_hash=sha,
            dhash=dh,
            is_corrupted=not is_valid,
            is_duplicate=is_dup,
            has_label=has_lbl,
            annotation_valid=ann_valid,
            annotation_source=ann_source,
            annotation_json=json.dumps(ann_boxes),
        )
        db.add(dimg)
        if is_valid and not is_dup and dc is not None:
            dc.image_count += 1
            valid_records.append(dimg)

    db.flush()

    # Reproducible stratified split (70% train / 15% val / 15% test) with no duplicate leakage
    if auto_split and len(valid_records) >= 10:
        unassigned = [img for img in valid_records if img.split == "unassigned"]
        if unassigned:
            y_labels = [img.class_id for img in unassigned]
            try:
                train_imgs, temp_imgs = train_test_split(
                    unassigned, test_size=0.30, random_state=seed, stratify=y_labels
                )
                temp_labels = [img.class_id for img in temp_imgs]
                val_imgs, test_imgs = train_test_split(
                    temp_imgs, test_size=0.50, random_state=seed, stratify=temp_labels
                )
            except ValueError:
                train_imgs, temp_imgs = train_test_split(unassigned, test_size=0.30, random_state=seed)
                val_imgs, test_imgs = train_test_split(temp_imgs, test_size=0.50, random_state=seed)

            for img in train_imgs:
                img.split = "train"
            for img in val_imgs:
                img.split = "val"
            for img in test_imgs:
                img.split = "test"

    train_cnt = sum(1 for img in valid_records if img.split == "train")
    val_cnt = sum(1 for img in valid_records if img.split == "val")
    test_cnt = sum(1 for img in valid_records if img.split == "test")

    # Build clean YOLO directory layout for training
    yolo_dir = root_path.parent / "yolo_formatted"
    _materialize_yolo_dataset(yolo_dir, valid_records, class_names)

    ds.total_images = len(valid_records)
    ds.total_classes = len(class_names)
    ds.train_count = train_cnt
    ds.val_count = val_cnt
    ds.test_count = test_cnt
    ds.corrupted_count = corrupted_count
    ds.duplicate_count = duplicate_count
    ds.missing_labels_count = missing_labels_count
    ds.annotation_mode = "cv_lesion_segmented" if auto_annotate_cv else discovered["layout"]
    ds.status = "Ready" if len(valid_records) > 0 else "Empty"

    metadata = {
        "name": ds.name,
        "source_url": ds.source_url,
        "license": ds.license,
        "total_images": ds.total_images,
        "total_classes": ds.total_classes,
        "train_count": train_cnt,
        "val_count": val_cnt,
        "test_count": test_cnt,
        "corrupted_count": corrupted_count,
        "duplicate_count": duplicate_count,
        "missing_labels_count": missing_labels_count,
        "yolo_yaml": str(yolo_dir / "data.yaml"),
        "classes": {dc.class_index: dc.name for dc in class_map.values()},
    }
    ds.metadata_json = json.dumps(metadata, indent=2)
    (root_path.parent / "metadata.json").write_text(ds.metadata_json, encoding="utf-8")

    db.commit()
    return metadata


def _materialize_yolo_dataset(yolo_dir: Path, valid_records: List[DatasetImage], class_names: List[str]):
    if yolo_dir.exists():
        shutil.rmtree(yolo_dir)
    for sp in ("train", "val", "test"):
        (yolo_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    for idx, img in enumerate(valid_records):
        sp = img.split if img.split in ("train", "val", "test") else "train"
        src_img = Path(img.filepath)
        dst_stem = f"{idx:05d}_{src_img.stem}"
        dst_img = yolo_dir / "images" / sp / f"{dst_stem}{src_img.suffix.lower()}"
        shutil.copy2(src_img, dst_img)

        dst_lbl = yolo_dir / "labels" / sp / f"{dst_stem}.txt"
        boxes = json.loads(img.annotation_json or "[]")
        if boxes:
            dst_lbl.write_text(
                "\n".join(
                    f"{b['class_id']} {b['cx']:.6f} {b['cy']:.6f} {b['w']:.6f} {b['h']:.6f}"
                    for b in boxes
                ) + "\n",
                encoding="utf-8",
            )
        else:
            dst_lbl.write_text("", encoding="utf-8")

    data_yaml = {
        "path": str(yolo_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_names),
        "names": {i: name for i, name in enumerate(class_names)},
    }
    with open(yolo_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)
