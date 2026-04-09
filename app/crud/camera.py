from sqlalchemy.orm import Session
from app.models.Camera import Camera
from app.schemas.camera import CameraCreate

def create_camera(db: Session, payload: CameraCreate) -> Camera:
    row = Camera(
        name=payload.name,
        source_type=payload.source_type,
        uri=payload.uri,
        service_id=payload.service_id
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row

def list_cameras(db: Session) -> list[Camera]:
    return db.query(Camera).order_by(Camera.id.desc()).all()