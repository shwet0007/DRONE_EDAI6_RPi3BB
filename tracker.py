from collections import defaultdict
import cv2
import numpy as np

class TrajectoryTracker:
    def __init__(self, max_history=30):
        # Store tracking history for trajectories
        self.track_history = defaultdict(lambda: [])
        self.max_history = max_history

    def update_and_draw(self, frame, track_ids, bboxes):
        """
        Updates trajectory history and draws trajectory lines on the frame.
        track_ids: list of tracking IDs from YOLO ByteTrack
        bboxes: list of [x1, y1, x2, y2] bounding boxes
        """
        for track_id, bbox in zip(track_ids, bboxes):
            x1, y1, x2, y2 = bbox
            # Calculate the center bottom of the bounding box
            center_x = int((x1 + x2) / 2)
            center_y = int(y2)  # Bottom of the bbox is often better for ground tracking
            
            # Update history
            self.track_history[track_id].append((center_x, center_y))
            if len(self.track_history[track_id]) > self.max_history:
                self.track_history[track_id].pop(0)
                
            # Draw trajectory
            points = np.hstack(self.track_history[track_id]).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [points], isClosed=False, color=(0, 255, 255), thickness=2)
            
        return frame
