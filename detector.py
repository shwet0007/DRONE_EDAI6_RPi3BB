import cv2
import time
import torch
from ultralytics import YOLO

torch.set_num_threads(2)


class DroneDetector:
    def __init__(self, model_path='yolov8n.pt', classes_path='coco.names'):
        print("Loading YOLOv8n person detection model...")
        self.model = YOLO(model_path)
        print("YOLO model loaded successfully")

        self.conf_threshold = 0.45
        self.frame_count = 0
        self.process_every_n_frames = 5
        self.last_detections = []

        self.stats = {
            'total_detections': 0,
            'active_tracks': 0,
            'class_counts': {},
            'fps': 0,
            'ui_logs': [],
            'ignored_count': 0
        }

    def add_ui_log(self, log_msg):
        self.stats['ui_logs'].insert(0, log_msg)
        if len(self.stats['ui_logs']) > 10:
            self.stats['ui_logs'].pop()

    def process_frame(self, frame):
        start_time = time.time()
        self.frame_count += 1

        # Raspberry Pi 3B optimization: small frame size
        frame = cv2.resize(frame, (320, 240))
        annotated_frame = frame.copy()

        current_counts = {}
        active_objects = 0
        ignored_objects = 0

        # Run YOLO only every Nth frame to reduce CPU load
        if self.frame_count % self.process_every_n_frames == 0:
            results = self.model.predict(
                frame,
                imgsz=320,
                conf=0.25,
                classes=[0],   # COCO class 0 = person
                verbose=False
            )

            self.last_detections = []

            if results and len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()

                for box, conf in zip(boxes, confs):
                    if conf < self.conf_threshold:
                        ignored_objects += 1
                        continue

                    x1, y1, x2, y2 = map(int, box)
                    w = x2 - x1
                    h = y2 - y1

                    # Ignore tiny detections
                    if w < 15 or h < 20:
                        ignored_objects += 1
                        continue

                    self.last_detections.append((x1, y1, x2, y2, conf))

        # Reuse last detections on skipped frames
        for x1, y1, x2, y2, conf in self.last_detections:
            active_objects += 1
            current_counts["PERSON"] = current_counts.get("PERSON", 0) + 1
            self.stats['total_detections'] += 1

            color = (0, 255, 0)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

            label = f"PERSON {int(conf * 100)}%"
            cv2.rectangle(
                annotated_frame,
                (x1, max(0, y1 - 22)),
                (x1 + 120, y1),
                color,
                -1
            )
            cv2.putText(
                annotated_frame,
                label,
                (x1 + 4, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 0),
                1
            )

            self.add_ui_log(f"PERSON detected - {conf:.2f}")

        end_time = time.time()

        self.stats['fps'] = int(1 / max((end_time - start_time), 0.001))
        self.stats['active_tracks'] = active_objects
        self.stats['class_counts'] = current_counts
        self.stats['ignored_count'] = ignored_objects

        cv2.putText(
            annotated_frame,
            "AeroRescue Pi 3B - Person Detection",
            (5, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1
        )

        return annotated_frame
