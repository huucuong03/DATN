import cv2
import time
from collections import defaultdict, deque
from ultralytics import YOLO


class PeopleCounter:
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        source=0,
        line_y: int = 250,
        line_offset: int = 20,
        conf: float = 0.25,
        show: bool = True,
    ):
        """
        model_path: đường dẫn model YOLO, ví dụ yolov8n.pt
        source: 0 = webcam, hoặc đường dẫn file video, hoặc RTSP URL
        line_y: vị trí đường đếm theo trục y
        line_offset: độ lệch cho vùng crossing
        conf: ngưỡng confidence
        show: có hiển thị cửa sổ video hay không
        """
        self.model = YOLO(model_path)
        self.source = source
        self.line_y = line_y
        self.line_offset = line_offset
        self.conf = conf
        self.show = show

        self.in_count = 0
        self.out_count = 0

        # Lưu lịch sử tâm bbox của mỗi track id
        self.track_history = defaultdict(lambda: deque(maxlen=10))

        # Tránh đếm trùng 1 track nhiều lần
        self.counted_ids = set()

        # Class id của person trong COCO = 0
        self.person_class_id = 0

    def _get_center(self, x1, y1, x2, y2):
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        return cx, cy

    def _draw_ui(self, frame, fps):
        h, w = frame.shape[:2]

        # Đường đếm chính
        cv2.line(frame, (0, self.line_y), (w, self.line_y), (0, 255, 255), 2)

        # Hai đường offset minh họa vùng crossing
        cv2.line(
            frame,
            (0, self.line_y - self.line_offset),
            (w, self.line_y - self.line_offset),
            (255, 0, 0),
            1,
        )
        cv2.line(
            frame,
            (0, self.line_y + self.line_offset),
            (w, self.line_y + self.line_offset),
            (0, 0, 255),
            1,
        )

        cv2.putText(
            frame,
            f"IN: {self.in_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"OUT: {self.out_count}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2,
        )
        cv2.putText(
            frame,
            f"FPS: {fps:.2f}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            "Press Q to quit",
            (20, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 200, 200),
            2,
        )

    def _update_count(self, track_id, cy):
        """
        Đếm khi 1 object đi qua line_y.
        - từ trên xuống dưới => IN
        - từ dưới lên trên => OUT
        """
        history = self.track_history[track_id]
        history.append(cy)

        if len(history) < 2:
            return

        prev_y = history[-2]
        curr_y = history[-1]

        if track_id in self.counted_ids:
            return

        # Từ trên xuống dưới qua line => IN
        if prev_y < self.line_y <= curr_y:
            self.in_count += 1
            self.counted_ids.add(track_id)

        # Từ dưới lên trên qua line => OUT
        elif prev_y > self.line_y >= curr_y:
            self.out_count += 1
            self.counted_ids.add(track_id)

    def run(self):
        cap = cv2.VideoCapture(self.source)

        if not cap.isOpened():
            raise RuntimeError(f"Không mở được nguồn video: {self.source}")

        prev_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Không đọc được frame hoặc đã hết video.")
                break

            # Tracking bằng YOLO
            results = self.model.track(
                frame,
                persist=True,
                classes=[self.person_class_id],
                conf=self.conf,
                verbose=False,
            )

            if results and len(results) > 0:
                result = results[0]

                if result.boxes is not None and result.boxes.id is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    track_ids = result.boxes.id.int().cpu().tolist()
                    class_ids = result.boxes.cls.int().cpu().tolist()
                    confs = result.boxes.conf.cpu().tolist()

                    for box, track_id, class_id, score in zip(
                        boxes, track_ids, class_ids, confs
                    ):
                        if class_id != self.person_class_id:
                            continue

                        x1, y1, x2, y2 = map(int, box)
                        cx, cy = self._get_center(x1, y1, x2, y2)

                        self._update_count(track_id, cy)

                        # Vẽ bbox
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                        cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

                        label = f"ID:{track_id} {score:.2f}"
                        cv2.putText(
                            frame,
                            label,
                            (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0),
                            2,
                        )

            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time

            self._draw_ui(frame, fps)

            if self.show:
                cv2.imshow("People Counter", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # Ví dụ:
    # source = 0                      # webcam
    # source = "test.mp4"            # file video
    # source = "rtsp://user:pass@ip:554/stream"  # camera IP

    source ="D:/DATN/app/videotest.mp4"

    counter = PeopleCounter(
        model_path="yolov8m.pt",
        source=source,
        line_y=250,
        line_offset=20,
        conf=0.35,
        show=True,
    )
    counter.run()