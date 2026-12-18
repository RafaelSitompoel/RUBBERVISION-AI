from database.db import Base, engine, SessionLocal, get_db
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


def init_db():
    Base.metadata.create_all(bind=engine)
