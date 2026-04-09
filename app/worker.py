import cv2
import threading
import time
from collections import defaultdict, deque

from ultralytics import YOLO


class CameraYoloWorker:
    def __init__(self, camera_id: int, source: str, line=None):
        self.camera_id = camera_id
        self.source = source
        self.line = [(0, 200), (150, 500)]

        self.model = YOLO("yolov8s.pt")

        self.cap = None
        self.running = False
        self.thread = None

        self.latest_frame = None
        self.frame_lock = threading.Lock()

        self.in_count = 0
        self.out_count = 0
        self.status = "offline"

        self.track_history = defaultdict(lambda: deque(maxlen=20))
        self.counted_ids = set()

    def side_of_line(self, point, a, b):
        return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])

    def update_count(self, track_id, center):
        history = self.track_history[track_id]
        history.append(center)

        if len(history) < 2 or track_id in self.counted_ids:
            return

        p1, p2 = self.line
        prev_point = history[-2]
        curr_point = history[-1]

        prev_side = self.side_of_line(prev_point, p1, p2)
        curr_side = self.side_of_line(curr_point, p1, p2)

        if prev_side < 0 and curr_side > 0:
            self.in_count += 1
            self.counted_ids.add(track_id)

        elif prev_side > 0 and curr_side < 0:
            self.out_count += 1
            self.counted_ids.add(track_id)

    def update_count(self, track_id, center):
        history = self.track_history[track_id]
        history.append(center)

        if len(history) < 2 or track_id in self.counted_ids:
            return

        p1, p2 = self.line
        prev_point = history[-2]
        curr_point = history[-1]

        prev_side = self.side_of_line(prev_point, p1, p2)
        curr_side = self.side_of_line(curr_point, p1, p2)

        if prev_side < 0 and curr_side > 0:
            self.in_count += 1
            self.counted_ids.add(track_id)
        elif prev_side > 0 and curr_side < 0:
            self.out_count += 1
            self.counted_ids.add(track_id)

    def draw_overlay(self, frame):
        p1, p2 = self.line
        cv2.line(frame, p1, p2, (0, 255, 255), 3)

        cv2.putText(
            frame,
            f"IN: {self.in_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"OUT: {self.out_count}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
        )
        cv2.putText(
            frame,
            f"Camera: {self.camera_id}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"Status: {self.status}",
            (20, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

    def process_frame(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=0.25,
            imgsz=960,
            verbose=False,
        )

        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().tolist()

            for box, track_id, conf in zip(boxes, ids, confs):
                x1, y1, x2, y2 = map(int, box)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                self.update_count(track_id, (cx, cy))

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)
                cv2.putText(
                    frame,
                    f"ID:{track_id} {conf:.2f}",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

        self.draw_overlay(frame)
        return frame

    def loop(self):
        self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            self.status = "error"
            return

        self.status = "online"

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.status = "offline"
                break

            annotated = self.process_frame(frame)

            with self.frame_lock:
                self.latest_frame = annotated.copy()

            time.sleep(0.01)

        if self.cap:
            self.cap.release()

    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)

    def get_jpeg_bytes(self):
        with self.frame_lock:
            if self.latest_frame is None:
                return None
            ok, buffer = cv2.imencode(".jpg", self.latest_frame)
            if not ok:
                return None
            return buffer.tobytes()

    def get_stats(self):
        return {
            "camera_id": self.camera_id,
            "in_count": self.in_count,
            "out_count": self.out_count,
            "occupancy": self.in_count - self.out_count,
            "status": self.status,
        }