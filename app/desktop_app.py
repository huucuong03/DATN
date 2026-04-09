import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QGroupBox,
    QFileDialog,
)


class VideoWorker(QThread):
    frame_ready = Signal(QImage)
    stats_ready = Signal(dict)
    status_ready = Signal(str)
    fps_ready = Signal(float)

    def __init__(self, source, parent=None):
        super().__init__(parent)
        self.source = str(source)
        self.running = False
        self.model = None

        # People counting by active track IDs
        self.people_count = 0
        self.active_tracks = {}
        self.min_hits = 2
        self.max_missing = 15

        # Model / tracking
        self.model_name = "yolov8s.pt"
        self.tracker_cfg = "bytetrack.yaml"
        self.conf = 0.22
        self.imgsz = 960
        self.max_process_width = 1280
        self.use_roi = False

        # ROI for this camera
        self.use_roi = True

        # Runtime
        self.frame_index = 0
        self.last_fps_ts = time.time()
        self.fps_counter = 0
        self.display_fps = 0.0

    def get_roi(self, frame):
        h, w = frame.shape[:2]

        x1 = int(w * 0.00)
        y1 = int(h * 0.06)
        x2 = int(w * 0.76)
        y2 = int(h * 0.93)

        return x1, y1, x2, y2

    def point_in_roi(self, pt, roi):
        x, y = pt
        x1, y1, x2, y2 = roi
        return x1 <= x <= x2 and y1 <= y <= y2

    def iou(self, a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)
        inter = iw * ih

        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter

        return inter / union if union > 0 else 0.0

    def valid_box(self, box):
        x1, y1, x2, y2 = box
        bw = x2 - x1
        bh = y2 - y1

        if bw < 20 or bh < 28:
            return False

        aspect = bw / max(bh, 1)
        if aspect > 1.8:
            return False

        return True

    def deduplicate_tracks(self, tracked_items, iou_thresh=0.65):
        tracked_items = sorted(tracked_items, key=lambda d: d["conf"], reverse=True)
        keep = []

        for item in tracked_items:
            overlapped = False
            for kept in keep:
                if self.iou(item["box"], kept["box"]) > iou_thresh:
                    overlapped = True
                    break
            if not overlapped:
                keep.append(item)

        return keep

    def detect_and_track(self, frame):
        roi = self.get_roi(frame) if self.use_roi else (0, 0, frame.shape[1], frame.shape[0])
        rx1, ry1, rx2, ry2 = roi
        roi_frame = frame[ry1:ry2, rx1:rx2]

        results = self.model.track(
            roi_frame,
            persist=True,
            tracker=self.tracker_cfg,
            classes=[0],
            conf=self.conf,
            imgsz=self.imgsz,
            verbose=False,
        )

        tracked = []

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            ids = results[0].boxes.id
            if ids is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()
                ids = ids.cpu().numpy().astype(int)

                for box, conf, track_id in zip(boxes, confs, ids):
                    x1, y1, x2, y2 = map(int, box)
                    tracked.append({
                        "id": int(track_id),
                        "box": [x1 + rx1, y1 + ry1, x2 + rx1, y2 + ry1],
                        "conf": float(conf),
                    })

        tracked = [t for t in tracked if self.valid_box(t["box"])]
        tracked = self.deduplicate_tracks(tracked, iou_thresh=0.65)

        return tracked, roi

    def update_people_count(self, tracked_items, roi):
        current_ids = set()

        for item in tracked_items:
            track_id = item["id"]
            if track_id <= 0:
                continue

            x1, y1, x2, y2 = item["box"]
            if not self.valid_box((x1, y1, x2, y2)):
                continue

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            if not self.point_in_roi((cx, cy), roi):
                continue

            current_ids.add(track_id)

            if track_id not in self.active_tracks:
                self.active_tracks[track_id] = {
                    "hits": 1,
                    "missing": 0,
                }
            else:
                self.active_tracks[track_id]["hits"] += 1
                self.active_tracks[track_id]["missing"] = 0

        for tid in list(self.active_tracks.keys()):
            if tid not in current_ids:
                self.active_tracks[tid]["missing"] += 1
                if self.active_tracks[tid]["missing"] > self.max_missing:
                    del self.active_tracks[tid]

        valid_ids = [
            tid for tid, info in self.active_tracks.items()
            if info["hits"] >= self.min_hits and info["missing"] <= self.max_missing
        ]

        self.people_count = len(valid_ids)

    def draw_overlay(self, frame, roi=None):
        if roi is not None:
            x1, y1, x2, y2 = roi
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

        cv2.putText(
            frame,
            f"People: {self.people_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"FPS: {self.display_fps:.1f}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2,
        )

    def update_fps(self):
        self.fps_counter += 1
        now = time.time()
        dt = now - self.last_fps_ts

        if dt >= 1.0:
            self.display_fps = self.fps_counter / dt
            self.fps_counter = 0
            self.last_fps_ts = now
            self.fps_ready.emit(self.display_fps)

    def process_frame(self, frame):
        h, w = frame.shape[:2]
        self.frame_index += 1

        tracks, roi = self.detect_and_track(frame)
        self.update_people_count(tracks, roi)

        for item in tracks:
            x1, y1, x2, y2 = item["box"]
            track_id = item["id"]
            conf = item["conf"]

            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            inside = self.point_in_roi((cx, cy), roi)
            color = (0, 200, 0) if inside else (120, 120, 120)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)
            cv2.putText(
                frame,
                f"ID:{track_id} {conf:.2f}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        self.draw_overlay(frame, roi)
        return frame

    def reset_state(self):
        self.people_count = 0
        self.active_tracks.clear()
        self.frame_index = 0
        self.last_fps_ts = time.time()
        self.fps_counter = 0
        self.display_fps = 0.0

    def run(self):
        self.running = True
        self.reset_state()

        is_webcam = self.source.isdigit()

        if not is_webcam and not Path(self.source).exists():
            self.status_ready.emit("error: file not found")
            self.running = False
            return

        self.status_ready.emit("loading model")

        try:
            self.model = YOLO(self.model_name)
        except Exception:
            self.status_ready.emit("error: model load failed")
            self.running = False
            return

        cap = cv2.VideoCapture(int(self.source) if is_webcam else self.source)

        if is_webcam:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            self.status_ready.emit("error: cannot open video")
            self.running = False
            return

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_time = 1.0 / src_fps if src_fps and src_fps > 1 else 1.0 / 25.0

        self.status_ready.emit("online")

        try:
            while self.running:
                loop_start = time.time()

                ret, frame = cap.read()
                if not ret:
                    if is_webcam:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.reset_state()
                    continue

                frame = self.process_frame(frame)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                bytes_per_line = ch * w

                qt_image = QImage(
                    rgb.data, w, h, bytes_per_line, QImage.Format_RGB888
                ).copy()

                self.frame_ready.emit(qt_image)
                self.stats_ready.emit({
                    "people_count": self.people_count,
                })

                self.update_fps()

                elapsed = time.time() - loop_start
                if not is_webcam:
                    remain = frame_time - elapsed
                    if remain > 0:
                        time.sleep(remain)

        finally:
            cap.release()
            self.running = False
            self.status_ready.emit("offline")

    def stop(self):
        self.running = False
        self.wait()


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Traffic Monitoring Desktop App")
        self.resize(1280, 820)

        base_dir = Path(__file__).resolve().parent
        self.selected_video = base_dir / "videos" / "test.mp4"

        self.video_label = QLabel("No video")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background: black; color: white;")
        self.video_label.setMinimumSize(880, 560)

        self.path_label = QLabel(f"Video: {self.selected_video}")
        self.status_label = QLabel("Status: idle")
        self.fps_label = QLabel("FPS: 0.0")
        self.people_label = QLabel("People: 0")

        self.open_btn = QPushButton("Open Video")
        self.start_btn = QPushButton("Start")
        self.stop_btn = QPushButton("Stop")

        self.open_btn.clicked.connect(self.open_video)
        self.start_btn.clicked.connect(self.start_worker)
        self.stop_btn.clicked.connect(self.stop_worker)

        stats_box = QGroupBox("Realtime Stats")
        stats_layout = QGridLayout()
        stats_layout.addWidget(self.path_label, 0, 0)
        stats_layout.addWidget(self.status_label, 1, 0)
        stats_layout.addWidget(self.fps_label, 2, 0)
        stats_layout.addWidget(self.people_label, 3, 0)
        stats_box.setLayout(stats_layout)

        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.open_btn)
        btn_layout.addWidget(self.start_btn)
        btn_layout.addWidget(self.stop_btn)

        right_layout = QVBoxLayout()
        right_layout.addWidget(stats_box)
        right_layout.addLayout(btn_layout)
        right_layout.addStretch()

        main_layout = QHBoxLayout()
        main_layout.addWidget(self.video_label, 3)
        main_layout.addLayout(right_layout, 1)

        self.setLayout(main_layout)
        self.worker = None

    def open_video(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Video",
            str(Path(self.selected_video).parent),
            "Video Files (*.mp4 *.avi *.mov *.mkv)"
        )
        if file_path:
            self.selected_video = Path(file_path)
            self.path_label.setText(f"Video: {self.selected_video}")

    def start_worker(self):
        if self.worker and self.worker.isRunning():
            return

        self.worker = VideoWorker(source=self.selected_video)
        self.worker.frame_ready.connect(self.update_frame)
        self.worker.stats_ready.connect(self.update_stats)
        self.worker.status_ready.connect(self.update_status)
        self.worker.fps_ready.connect(self.update_fps)
        self.worker.start()

    def stop_worker(self):
        if self.worker:
            self.worker.stop()
            self.worker = None
            self.video_label.setText("Stopped")
            self.status_label.setText("Status: stopped")

    def update_frame(self, image: QImage):
        pixmap = QPixmap.fromImage(image)
        self.video_label.setPixmap(
            pixmap.scaled(
                self.video_label.width(),
                self.video_label.height(),
                Qt.KeepAspectRatio,
                Qt.FastTransformation,
            )
        )

    def update_stats(self, stats: dict):
        self.people_label.setText(f"People: {stats['people_count']}")

    def update_status(self, status: str):
        self.status_label.setText(f"Status: {status}")

    def update_fps(self, fps: float):
        self.fps_label.setText(f"FPS: {fps:.1f}")

    def closeEvent(self, event):
        if self.worker:
            self.worker.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())