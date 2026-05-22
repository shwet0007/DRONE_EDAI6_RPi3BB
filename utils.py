import os
import cv2
import numpy as np
import datetime
import csv

def init_directories():
    dirs = ['dataset', 'videos', 'detections', 'recordings', 'snapshots', 'logs']
    for d in dirs:
        os.makedirs(d, exist_ok=True)

def is_inside_polygon(point, polygon):
    """
    Check if a point (x, y) is inside a given polygon using cv2.pointPolygonTest
    polygon: list of points [(x1, y1), (x2, y2), ...]
    """
    if not polygon or len(polygon) < 3:
        return False
    poly_array = np.array(polygon, np.int32)
    # pointPolygonTest returns +1 if inside, 0 if on edge, -1 if outside
    result = cv2.pointPolygonTest(poly_array, point, False)
    return result >= 0

def log_event(event_type, details):
    """
    Logs an event to a CSV file.
    """
    log_dir = 'logs'
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"events_{datetime.date.today()}.csv")
    file_exists = os.path.isfile(log_file)
    
    with open(log_file, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['Timestamp', 'Event Type', 'Details'])
        
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        writer.writerow([timestamp, event_type, details])

def save_snapshot(frame, prefix="snapshot"):
    """
    Saves a snapshot to the snapshots directory.
    """
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{prefix}_{timestamp}.jpg"
    filepath = os.path.join('snapshots', filename)
    cv2.imwrite(filepath, frame)
    return filepath
