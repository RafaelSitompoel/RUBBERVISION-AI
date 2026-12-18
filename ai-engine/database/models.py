from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Boolean,
    Text,
    DateTime,
    ForeignKey,
)
from sqlalchemy.orm import relationship
from database.db import Base


def utcnow():
    return datetime.now(timezone.utc)


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False, unique=True)
    source_url = Column(String(512), default="")
    license = Column(String(255), default="")
    root_path = Column(String(512), nullable=False)
    status = Column(String(64), default="Ready")
    total_images = Column(Integer, default=0)
    total_classes = Column(Integer, default=0)
    train_count = Column(Integer, default=0)
    val_count = Column(Integer, default=0)
    test_count = Column(Integer, default=0)
    corrupted_count = Column(Integer, default=0)
    duplicate_count = Column(Integer, default=0)
    missing_labels_count = Column(Integer, default=0)
    annotation_mode = Column(String(64), default="none")
    metadata_json = Column(Text, default="{}")
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)

    classes = relationship("DiseaseClass", back_populates="dataset", cascade="all, delete-orphan")
    images = relationship("DatasetImage", back_populates="dataset", cascade="all, delete-orphan")


class DiseaseClass(Base):
    __tablename__ = "disease_classes"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False)
    class_index = Column(Integer, nullable=False)
    name = Column(String(128), nullable=False)
    display_name = Column(String(128), nullable=False)
    scientific_name = Column(String(255), default="Hevea brasiliensis")
    image_count = Column(Integer, default=0)
    is_healthy = Column(Boolean, default=False)
    description = Column(Text, default="")

    dataset = relationship("Dataset", back_populates="classes")
    images = relationship("DatasetImage", back_populates="disease_class")


class DatasetImage(Base):
    __tablename__ = "dataset_images"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False)
    class_id = Column(Integer, ForeignKey("disease_classes.id"), nullable=True)
    filename = Column(String(255), nullable=False)
    filepath = Column(String(512), nullable=False)
    label_path = Column(String(512), default="")
    split = Column(String(32), default="unassigned")  # train | val | test | unassigned
    width = Column(Integer, default=0)
    height = Column(Integer, default=0)
    file_size_bytes = Column(Integer, default=0)
    file_hash = Column(String(64), default="", index=True)
    dhash = Column(String(64), default="")
    is_corrupted = Column(Boolean, default=False)
    is_duplicate = Column(Boolean, default=False)
    has_label = Column(Boolean, default=False)
    annotation_valid = Column(Boolean, default=False)
    annotation_source = Column(String(64), default="none")
    annotation_json = Column(Text, default="[]")
    created_at = Column(DateTime, default=utcnow)

    dataset = relationship("Dataset", back_populates="images")
    disease_class = relationship("DiseaseClass", back_populates="images")


class AIModel(Base):
    __tablename__ = "models"

    id = Column(Integer, primary_key=True, index=True)
    model_type = Column(String(64), nullable=False)  # yolo | random_forest
    name = Column(String(255), nullable=False)
    version = Column(String(64), nullable=False)
    training_date = Column(DateTime, nullable=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=True)
    dataset_name = Column(String(255), default="")
    status = Column(String(64), default="Not Trained")
    metrics_json = Column(Text, default="{}")
    config_json = Column(Text, default="{}")
    file_path = Column(String(512), default="")
    file_size_bytes = Column(Integer, default=0)
    is_active = Column(Boolean, default=False)
    created_at = Column(DateTime, default=utcnow)


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id = Column(Integer, primary_key=True, index=True)
    model_type = Column(String(64), nullable=False)  # yolo | random_forest
    status = Column(String(64), default="pending")  # pending | running | completed | failed
    progress = Column(Float, default=0.0)
    current_epoch = Column(Integer, default=0)
    total_epochs = Column(Integer, default=0)
    message = Column(String(512), default="")
    logs_json = Column(Text, default="[]")
    metrics_json = Column(Text, default="{}")
    started_at = Column(DateTime, default=utcnow)
    finished_at = Column(DateTime, nullable=True)


class Project(Base):
    __tablename__ = "projects"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    location = Column(String(255), default="")
    tree_count = Column(Integer, default=0)
    clone_variety = Column(String(128), default="Hevea brasiliensis")
    description = Column(Text, default="")
    created_at = Column(DateTime, default=utcnow)


class ScanRecord(Base):
    __tablename__ = "scans"

    id = Column(Integer, primary_key=True, index=True)
    scan_uid = Column(String(64), unique=True, index=True, nullable=False)
    plant_name = Column(String(255), default="Hevea brasiliensis (Rubber Tree)")
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=True)
    original_image_path = Column(String(512), nullable=False)
    detection_image_path = Column(String(512), default="")
    yolo_disease = Column(String(128), default="Not Available")
    yolo_confidence = Column(Float, default=0.0)
    yolo_boxes_json = Column(Text, default="[]")
    detected_regions_count = Column(Integer, default=0)
    rf_disease = Column(String(128), default="Not Available")
    rf_probability = Column(Float, default=0.0)
    rf_probabilities_json = Column(Text, default="{}")
    final_disease = Column(String(128), default="Uncertain")
    models_agree = Column(Boolean, default=False)
    needs_review = Column(Boolean, default=True)
    severity_score = Column(Float, default=0.0)
    severity_level = Column(String(64), default="None")
    leaf_area_px = Column(Integer, default=0)
    lesion_area_px = Column(Integer, default=0)
    diagnosis_summary = Column(Text, default="")
    processing_time_ms = Column(Float, default=0.0)
    notes = Column(Text, default="")
    created_at = Column(DateTime, default=utcnow)


class Notification(Base):
    __tablename__ = "notifications"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(255), nullable=False)
    message = Column(Text, nullable=False)
    level = Column(String(32), default="info")  # info | success | warning | error
    is_read = Column(Boolean, default=False)
    created_at = Column(DateTime, default=utcnow)


class AppSetting(Base):
    __tablename__ = "settings"

    key = Column(String(128), primary_key=True)
    value = Column(Text, default="")
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)
