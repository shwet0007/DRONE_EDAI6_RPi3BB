# ESP32-CAM Based Real-Time Drone Surveillance System

An advanced AI-powered drone surveillance and monitoring system utilizing YOLOv8 Nano for real-time edge-optimized object detection directly from an ESP32-CAM wireless feed.

## Features
- **ESP32-CAM Stream Integration**: Connects dynamically to `http://10.144.36.89:81/stream` with auto-reconnection and anti-freeze handling.
- **Real-Time Detection**: High FPS inference using YOLOv8 Nano.
- **Motion Detection Optimization**: Skips inference processing when no motion is detected to save CPU/GPU.
- **Object Tracking**: Built-in ByteTrack trajectory tracing.
- **Human & Vehicle Alerts**: Distinct highlighting for humans/vehicles and automatic snapshot capture.
- **Geofencing & Intrusion Alerts**: Define restricted zones and trigger alerts.
- **Heatmap Analytics**: Track object densities over time.
- **AI Analytics Dashboard**: A sleek, glassmorphic Flask web interface.

## Prerequisites
- Python 3.8+
- Active ESP32-CAM streaming on the same local network

## Setup Instructions

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the Application**
   ```bash
   python app.py
   ```
3. **Access the Dashboard**
   Open your browser and navigate to `http://localhost:5000`

## Configuration
To change the ESP32-CAM stream URL, modify `VIDEO_SOURCE` in `app.py`:
```python
VIDEO_SOURCE = "http://10.144.36.89:81/stream"
```

## Output Folders
- `detections/`: Stored analysis data.
- `snapshots/`: Human alerts and intrusion alert captures.
- `recordings/`: Saved video segments (to be implemented).
- `logs/`: CSV logs of all detected events and intrusions.

## Architecture
- `app.py`: Flask application and API server.
- `stream_handler.py`: Background thread for fetching stream frames and auto-reconnecting.
- `detector.py`: Core YOLOv8 inference wrapper with motion optimization and visualizer.
- `tracker.py`: Trajectory tracking logic.
- `utils.py`: Helper functions for geofencing and logging.

## Raspberry Pi 3B Setup

This optimized version is configured for Raspberry Pi 3B with 1GB RAM and ESP32-CAM live stream.

### Recommended Raspberry Pi settings

- ESP32-CAM resolution: QVGA / 320x240
- YOLO image size: 320
- Detection class: person only, COCO class `0`
- Frame skipping: process every 5th frame
- Browser stream: around 10 FPS
- JPEG quality: around 60
- Use Raspberry Pi OS 64-bit if possible

### Install system dependencies

```bash
sudo apt update
sudo apt install -y python3-full python3-venv python3-pip python3-opencv libopenblas-dev libatlas-base-dev
```

### Create virtual environment

```bash
cd ~/DRONE_EDAI6-main
python3 -m venv --system-site-packages venv
source venv/bin/activate
```

### Install Python dependencies

```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### Run the project

```bash
python app.py
```

Open the dashboard:

```text
http://localhost:5000
```

From another device on the same Wi-Fi:

```text
http://RASPBERRY_PI_IP:5000
```

### Important

For Raspberry Pi, do not install `opencv-python` using pip. OpenCV should be installed using:

```bash
sudo apt install python3-opencv
```
