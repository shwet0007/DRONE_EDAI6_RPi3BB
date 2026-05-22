import cv2
import time
import threading
import numpy as np

class StreamHandler:
    def __init__(self, stream_url):
        self.stream_url = stream_url
        self.cap = None
        self.connected = False
        self.lock = threading.Lock()
        self.latest_frame = None
        self.running = True
        self.frame_counter = 0
        
        # Start connection thread
        self.thread = threading.Thread(target=self._update_stream, daemon=True)
        self.thread.start()

    def _update_stream(self):
        failed_frames = 0
        while self.running:
            if not self.connected or self.cap is None or not self.cap.isOpened():
                print(f"Connecting to ESP32-CAM Stream FFMPEG: {self.stream_url} ...")
                self.cap = cv2.VideoCapture(self.stream_url, cv2.CAP_FFMPEG)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                
                # Connection warmup
                time.sleep(2)
                
                if self.cap.isOpened():
                    self.connected = True
                    failed_frames = 0
                    print("ESP32-CAM Stream connected successfully.")
                else:
                    self.connected = False
                    print("Failed to open ESP32 stream. Retrying in 2 seconds...")
                    time.sleep(2)
                    continue

            try:
                success, frame = self.cap.read()
                
                if not success or frame is None or frame.size == 0:
                    failed_frames += 1
                    if failed_frames > 30:
                        print(f"Failed {failed_frames} consecutive frames. Reconnecting...")
                        self.connected = False
                        if self.cap:
                            self.cap.release()
                    continue
                
                failed_frames = 0
                self.frame_counter += 1
                
                frame = cv2.resize(frame, (320, 240))
                with self.lock:
                    self.latest_frame = frame
                    
            except Exception as e:
                print(f"Error reading frame: {e}")
                failed_frames += 1
                if failed_frames > 30:
                    self.connected = False
                    if self.cap:
                        self.cap.release()

    def get_frame(self):
        with self.lock:
            if self.latest_frame is not None:
                return self.latest_frame.copy()
            return None

    def is_connected(self):
        return self.connected
        
    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
