from sqlalchemy import Column, Integer, String, ForeignKey
from sqlalchemy.orm import relationship

from app.database import Base


class Camera(Base):
    __tablename__ = "cameras"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    source_type = Column(String(20), nullable=False)   # mock | file | rtsp | usb
    uri = Column(String(1000), nullable=True)

    service_id = Column(Integer, ForeignKey("services.id"), nullable=False)

    service = relationship("Service", back_populates="cameras")

    overlays = relationship(
        "Overlay",
        back_populates="camera",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    line_events = relationship(
        "LineEvent",
        back_populates="camera",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    zone_events = relationship(
        "ZoneEvent",
        back_populates="camera",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    occupancy_snapshots = relationship(
        "OccupancySnapshot",
        back_populates="camera",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    daily_summaries = relationship(
        "DailySummary",
        back_populates="camera",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self):
        return (
            f"<Camera(id={self.id}, name='{self.name}', "
            f"source_type='{self.source_type}', service_id={self.service_id})>"
        )