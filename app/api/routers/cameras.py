from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.schemas.camera import CameraCreate, CameraResponse
from app.crud import camera as crud_camera

router = APIRouter(prefix="", tags=["Cameras"])

@router.post("/cameras", response_model=CameraResponse)
def create_camera(payload: CameraCreate, db: Session = Depends(get_db)):
    return crud_camera.create_camera(db, payload)

@router.get("/cameras", response_model=list[CameraResponse])
def get_cameras(db: Session = Depends(get_db)):
    return crud_camera.list_cameras(db)