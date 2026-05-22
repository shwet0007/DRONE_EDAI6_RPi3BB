from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
from detector import DroneDetector
from utils import init_directories
from stream_handler import StreamHandler
import time
import threading

app = Flask(__name__)
# Initialize the detector
detector = DroneDetector(model_path='person.onnx', classes_path='coco.names')

# ESP32-CAM Live Stream URL
VIDEO_SOURCE = "http://10.144.36.89:81/stream"
stream = StreamHandler(VIDEO_SOURCE)

# Global variables for the latest processed frame
latest_encoded_frame = None
lock = threading.Lock()


def process_stream_background():
    global latest_encoded_frame
    frame_counter = 0
    while True:
        try:
            if not stream.is_connected():
                time.sleep(0.5)
                # DO NOT send fallback frame to prevent browser caching a static image
                continue

            frame = stream.get_frame()
            if frame is None or frame.size == 0:
                time.sleep(0.05)
                continue

            # Process frame with YOLOv8
            # Temporarily bypass YOLO if requested, but let's keep it since it works
            annotated_frame = detector.process_frame(frame)

            # Add connection status
            cv2.putText(
                annotated_frame,
                "ESP32 Connected",
                (5, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1
            )

            # Encode frame to JPEG
            ret, buffer = cv2.imencode(
                '.jpg',
                annotated_frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 60]
            )
            if ret:
                with lock:
                    latest_encoded_frame = buffer.tobytes()
                # Removed terminal spam: print("YOLO inference success")
            else:
                print("JPEG encoding failed")

            # Sleep slightly to prevent 100% CPU on extremely fast loops
            time.sleep(0.05)

        except Exception as e:
            print(f"Error in background YOLO pipeline: {e}")
            time.sleep(0.1)


# Start YOLO inference thread
inference_thread = threading.Thread(target=process_stream_background, daemon=True)
inference_thread.start()


def generate_frames():
    while True:
        try:
            with lock:
                frame_bytes = latest_encoded_frame

            if frame_bytes is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

            # Stream at ~10 fps to the browser
            time.sleep(1/10.0)
        except Exception as e:
            print(f"Generator error: {e}")
            continue


@app.route('/')
def index():
    return render_template('index.html')


from flask import request


@app.route('/update_threshold', methods=['POST'])
def update_threshold():
    data = request.json
    if 'threshold' in data:
        try:
            val = float(data['threshold'])
            if 0.1 <= val <= 0.95:
                detector.conf_threshold = val
                return jsonify({"status": "success", "new_threshold": val})
        except:
            pass
    return jsonify({"status": "error"}), 400


@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/stats')
def stats():
    stats_data = detector.stats.copy()
    stats_data['connected'] = stream.is_connected()
    return jsonify(stats_data)


if __name__ == '__main__':
    init_directories()
    app.run(host='0.0.0.0', port=5000, debug=False)
