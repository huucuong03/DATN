from pydantic import BaseModel
from typing import List, Optional

# ---- Camera ----
class CameraCreate(BaseModel):
    name: str
    source_type: str              # rtsp | usb | mock
    uri: Optional[str] = None
    service_id: Optional[int] = None

class CameraResponse(CameraCreate):
    id: int
    class Config:
        from_attributes = True


# ---- Service ----
class ServiceCreate(BaseModel):
    name: str

class ServiceResponse(ServiceCreate):
    id: int
    class Config:
        from_attributes = True


# ---- Overlay ----
class OverlayCreate(BaseModel):
    camera_id: int
    type: str
    shape: str
    color: str
    points: List[list]

class OverlayResponse(OverlayCreate):
    id: int
    class Config:
        from_attributes = True