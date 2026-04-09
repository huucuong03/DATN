from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, Literal


class CameraCreate(BaseModel):
    name: str = Field(..., max_length=255)
    source_type: Literal["mock", "file", "rtsp", "usb"]
    uri: Optional[str] = Field(None, max_length=1000)
    service_id: int


class CameraUpdate(BaseModel):
    name: Optional[str] = Field(None, max_length=255)
    source_type: Optional[Literal["mock", "file", "rtsp", "usb"]] = None
    uri: Optional[str] = Field(None, max_length=1000)
    service_id: Optional[int] = None


class CameraResponse(BaseModel):
    id: int
    name: str
    source_type: Literal["mock", "file", "rtsp", "usb"]
    uri: Optional[str] = None
    service_id: int

    model_config = ConfigDict(from_attributes=True)