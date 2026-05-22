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

This project is optimized for Raspberry Pi 3B with 1GB RAM for person-only detection.

### Important

Use Raspberry Pi OS 64-bit. YOLOv8/Ultralytics is not recommended on 32-bit Raspberry Pi OS.

### Install system dependencies

```bash
sudo apt update
sudo apt install -y python3-full python3-venv python3-pip python3-opencv git unzip libopenblas-dev libatlas-base-dev dphys-swapfile
```

### Increase swap

```bash
sudo sed -i 's/^CONF_SWAPSIZE=.*/CONF_SWAPSIZE=2048/' /etc/dphys-swapfile
sudo systemctl restart dphys-swapfile
free -h
```

### Create virtual environment

```bash
cd ~/DRONE_EDAI6_RPi3B
python3 -m venv --system-site-packages venv
source venv/bin/activate
```

### Install Python packages

```bash
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### Run project

```bash
python app.py
```

Open dashboard:

```text
http://localhost:5000
```

### Recommended ESP32-CAM settings

Resolution: QVGA / 320x240
Quality: 12 to 15
YOLO model: yolov8n.pt
YOLO image size: 320
Detection class: person only
Process every 5th frame
Browser stream: around 10 FPS
JPEG quality: 60
