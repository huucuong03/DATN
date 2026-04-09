from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.worker import CameraYoloWorker

app = FastAPI(title="Traffic Monitoring System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

workers = {
    1: CameraYoloWorker(
        camera_id=1,
        source="videos/test.mp4",
        line=[(120, 250), (540, 245)],
    )
}

for worker in workers.values():
    worker.start()


@app.get("/")
def root():
    return {"message": "Traffic Monitoring System Running"}


@app.get("/api/cameras")
def get_cameras():
    return [
        {
            "id": 1,
            "name": "Demo Video Camera",
            "source_type": "file",
            "uri": "videos/test.mp4",
            "service_id": 1,
            "status": workers[1].status,
        }
    ]


@app.get("/api/cameras/{camera_id}")
def get_camera(camera_id: int):
    worker = workers.get(camera_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Camera not found")

    return {
        "id": camera_id,
        "name": "Demo Video Camera",
        "source_type": "file",
        "uri": worker.source,
        "service_id": 1,
        "status": worker.status,
    }


@app.get("/api/cameras/{camera_id}/stats")
def get_camera_stats(camera_id: int):
    worker = workers.get(camera_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Camera not found")
    return worker.get_stats()


def mjpeg_generator(worker: CameraYoloWorker):
    while True:
        jpg = worker.get_jpeg_bytes()
        if jpg is None:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        )


@app.get("/stream/{camera_id}")
def stream_camera(camera_id: int):
    worker = workers.get(camera_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Camera not found")

    return StreamingResponse(
        mjpeg_generator(worker),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )