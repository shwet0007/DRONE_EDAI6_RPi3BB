import cv2
import time
import numpy as np


class DroneDetector:
    def __init__(self, model_path="person.onnx", classes_path="coco.names"):
        print("Loading ONNX person detection model using OpenCV DNN...")

        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        print("ONNX model loaded successfully")

        self.input_size = 320
        self.conf_threshold = 0.45
        self.nms_threshold = 0.45

        self.frame_count = 0
        self.process_every_n_frames = 5
        self.last_detections = []

        self.stats = {
            "total_detections": 0,
            "active_tracks": 0,
            "class_counts": {},
            "fps": 0,
            "ui_logs": [],
            "ignored_count": 0,
        }

    def add_ui_log(self, log_msg):
        self.stats["ui_logs"].insert(0, log_msg)
        if len(self.stats["ui_logs"]) > 10:
            self.stats["ui_logs"].pop()

    def process_frame(self, frame):
        start_time = time.time()
        self.frame_count += 1

        frame = cv2.resize(frame, (320, 240))
        annotated_frame = frame.copy()

        frame_h, frame_w = frame.shape[:2]

        current_counts = {}
        active_objects = 0
        ignored_objects = 0

        if self.frame_count % self.process_every_n_frames == 0:
            blob = cv2.dnn.blobFromImage(
                frame,
                scalefactor=1 / 255.0,
                size=(self.input_size, self.input_size),
                mean=(0, 0, 0),
                swapRB=True,
                crop=False,
            )

            self.net.setInput(blob)
            outputs = self.net.forward()

            predictions = outputs[0]

            if predictions.ndim == 3:
                predictions = predictions[0]

            if predictions.shape[0] < predictions.shape[1]:
                predictions = predictions.T

            boxes = []
            confidences = []

            x_scale = frame_w / self.input_size
            y_scale = frame_h / self.input_size

            for pred in predictions:
                class_scores = pred[4:]

                if len(class_scores) == 0:
                    continue

                class_id = int(np.argmax(class_scores))
                confidence = float(class_scores[class_id])

                if class_id != 0:
                    continue

                if confidence < self.conf_threshold:
                    ignored_objects += 1
                    continue

                x_center, y_center, box_w, box_h = pred[:4]

                x = int((x_center - box_w / 2) * x_scale)
                y = int((y_center - box_h / 2) * y_scale)
                w = int(box_w * x_scale)
                h = int(box_h * y_scale)

                if w < 15 or h < 20:
                    ignored_objects += 1
                    continue

                boxes.append([x, y, w, h])
                confidences.append(confidence)

            indexes = cv2.dnn.NMSBoxes(
                boxes,
                confidences,
                self.conf_threshold,
                self.nms_threshold,
            )

            self.last_detections = []

            if len(indexes) > 0:
                for i in indexes.flatten():
                    x, y, w, h = boxes[i]
                    conf = confidences[i]
                    self.last_detections.append((x, y, x + w, y + h, conf))

        for x1, y1, x2, y2, conf in self.last_detections:
            active_objects += 1
            current_counts["PERSON"] = current_counts.get("PERSON", 0) + 1
            self.stats["total_detections"] += 1

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame_w - 1, x2)
            y2 = min(frame_h - 1, y2)

            color = (0, 255, 0)

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                color,
                2,
            )

            label = f"PERSON {int(conf * 100)}%"

            cv2.rectangle(
                annotated_frame,
                (x1, max(0, y1 - 22)),
                (min(frame_w - 1, x1 + 125), y1),
                color,
                -1,
            )

            cv2.putText(
                annotated_frame,
                label,
                (x1 + 4, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 0),
                1,
            )

            self.add_ui_log(f"PERSON detected - {conf:.2f}")

        end_time = time.time()

        self.stats["fps"] = int(1 / max((end_time - start_time), 0.001))
        self.stats["active_tracks"] = active_objects
        self.stats["class_counts"] = current_counts
        self.stats["ignored_count"] = ignored_objects

        cv2.putText(
            annotated_frame,
            "AeroRescue Pi 3B - ONNX Person Detection",
            (5, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
        )

        return annotated_frame
