import cv2
import numpy as np
import time
from collections import deque
from math import sqrt

# --- Configuration Constants ---
ID_PREFIX = "W"
MAX_ID_AGE_SECONDS = 3.0  # How long to remember an ID after it leaves the frame
IOU_THRESHOLD = 0.3       # Minimum IoU to consider a detection a match

# Colors (B, G, R)
COLOR_SAFE = (0, 255, 136)      # Electric green #00ff88
COLOR_VIOLATION = (51, 51, 255) # Danger red #ff3333
COLOR_UNKNOWN = (11, 158, 245)  # Amber #f59e0b
COLOR_GRID = (100, 100, 100)    # Grey for grid lines

# Drawing parameters
CORNER_LENGTH = 20
BOX_THICKNESS = 2
TEXT_SCALE_ID = 0.55
TEXT_SCALE_STATUS = 0.5
TEXT_THICKNESS = 1

class BodyTracker:
    def __init__(self, heatmap_rows=3, heatmap_cols=3):
        self.tracked_workers = {}  # {worker_id: WorkerData}
        self.next_worker_id = 1
        self.frame_count = 0
        self.heatmap_rows = heatmap_rows
        self.heatmap_cols = heatmap_cols
        self.last_frame_time = time.time()

    def update(self, detections, frame_shape, current_time):
        self.frame_count += 1
        current_frame_time = current_time
        delta_time = current_frame_time - self.last_frame_time
        self.last_frame_time = current_frame_time

        current_bboxes = []
        current_classes = []
        current_confs = []
        current_keypoints = []

        if detections and detections.boxes:
            for box in detections.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                current_bboxes.append((x1, y1, x2, y2))
                current_classes.append(int(box.cls[0]))
                current_confs.append(float(box.conf[0]))
                current_keypoints.append(detections.keypoints.xy if detections.keypoints else None)

        # --- Match existing workers to current detections ---
        matched_indices = set()
        updated_workers = {}

        for worker_id, worker_data in self.tracked_workers.items():
            best_match_iou = -1
            best_match_idx = -1

            for i, current_bbox in enumerate(current_bboxes):
                if i in matched_indices:
                    continue
                iou = self._calculate_iou(worker_data.last_bbox, current_bbox)
                if iou > best_match_iou:
                    best_match_iou = iou
                    best_match_idx = i

            if best_match_iou >= IOU_THRESHOLD:
                # Update existing worker
                worker_data.update(
                    current_bboxes[best_match_idx],
                    current_classes[best_match_idx],
                    current_confs[best_match_idx],
                    current_keypoints[best_match_idx],
                    frame_shape,
                    current_frame_time,
                    delta_time,
                    self.heatmap_rows,
                    self.heatmap_cols
                )
                updated_workers[worker_id] = worker_data
                matched_indices.add(best_match_idx)
            else:
                # Worker not matched in current frame, mark for potential removal
                worker_data.last_seen_time = current_frame_time # Keep updating last_seen_time to track absence
                updated_workers[worker_id] = worker_data

        # --- Add new workers for unmatched detections ---
        for i, current_bbox in enumerate(current_bboxes):
            if i not in matched_indices:
                # Check if this is a returning worker
                reassigned = False
                for worker_id, worker_data in self.tracked_workers.items():
                    if (current_frame_time - worker_data.last_seen_time < MAX_ID_AGE_SECONDS and
                            self._calculate_iou(worker_data.last_bbox, current_bbox) >= IOU_THRESHOLD):
                        # Reassign old ID
                        worker_data.update(
                            current_bbox,
                            current_classes[i],
                            current_confs[i],
                            current_keypoints[i],
                            frame_shape,
                            current_frame_time,
                            delta_time,
                            self.heatmap_rows,
                            self.heatmap_cols
                        )
                        updated_workers[worker_id] = worker_data
                        reassigned = True
                        break
                if not reassigned:
                    # Create new worker
                    new_worker_id = f"{ID_PREFIX}{self.next_worker_id:03d}"
                    self.next_worker_id += 1
                    worker_data = WorkerData(
                        new_worker_id,
                        current_bbox,
                        current_classes[i],
                        current_confs[i],
                        current_keypoints[i],
                        frame_shape,
                        current_frame_time,
                        self.heatmap_rows,
                        self.heatmap_cols
                    )
                    updated_workers[new_worker_id] = worker_data

        # --- Remove old workers ---
        self.tracked_workers = {
            worker_id: worker_data
            for worker_id, worker_data in updated_workers.items()
            if (current_frame_time - worker_data.last_seen_time < MAX_ID_AGE_SECONDS) or worker_data.is_active_in_frame
        }

        # Reset active status for next frame
        for worker_data in self.tracked_workers.values():
            worker_data.is_active_in_frame = False

        return list(self.tracked_workers.values())

    def draw_boxes(self, frame, current_time):
        for worker_id, worker_data in self.tracked_workers.items():
            x1, y1, x2, y2 = worker_data.last_bbox
            
            # Determine color and status text
            if worker_data.ppe_violation:
                color = COLOR_VIOLATION
                status_text = "⚠ DANGER"
                # Flashing animation for violation
                if int(current_time * 5) % 2 == 0: # Flash every 200ms (5Hz)
                    color = (0, 0, 0) # Black or transparent
            elif (worker_data.ppe_status.get('helmet') and worker_data.ppe_status.get('vest') and 
                  worker_data.ppe_status.get('gloves') and worker_data.ppe_status.get('reflectors') and 
                  worker_data.ppe_status.get('boots')):
                color = COLOR_SAFE
                status_text = "SAFE"
            else:
                color = COLOR_UNKNOWN
                status_text = "Analyzing..."

            # Draw L-corner box
            self._draw_l_corner_box(frame, x1, y1, x2, y2, color, BOX_THICKNESS, CORNER_LENGTH)
            # Note: Redundant labels removed; HUD text is now handled by recognition_overlay.py

    def draw_zone_grid(self, frame):
        h, w, _ = frame.shape
        for i in range(1, self.heatmap_rows):
            y = int(i * h / self.heatmap_rows)
            cv2.line(frame, (0, y), (w, y), COLOR_GRID, 1, cv2.LINE_AA)
        for i in range(1, self.heatmap_cols):
            x = int(i * w / self.heatmap_cols)
            cv2.line(frame, (x, 0), (x, h), COLOR_GRID, 1, cv2.LINE_AA)

    def get_workers(self):
        return list(self.tracked_workers.values())

    def reset(self):
        self.tracked_workers = {}
        self.next_worker_id = 1
        self.frame_count = 0

    def _calculate_iou(self, boxA, boxB):
        # boxA and boxB are (x1, y1, x2, y2)
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)

        boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
        boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)

        iou = interArea / float(boxAArea + boxBArea - interArea)
        return iou

    def _get_zone(self, cx, cy, frame_shape):
        h, w, _ = frame_shape
        col = max(0, min(int(cx / w * self.heatmap_cols), self.heatmap_cols - 1))
        row = max(0, min(int(cy / h * self.heatmap_rows), self.heatmap_rows - 1))
        
        # Map to A1, A2, B1, B2 etc.
        zone_char = chr(ord('A') + row)
        zone_num = col + 1
        return f"{zone_char}{zone_num}"

    def _draw_l_corner_box(self, frame, x1, y1, x2, y2, color, thickness=2, length=20):
        # Clip coordinates to frame bounds to prevent OpenCV crashes
        h, w = frame.shape[:2]
        x1, y1 = max(0, min(w-1, x1)), max(0, min(h-1, y1))
        x2, y2 = max(0, min(w-1, x2)), max(0, min(h-1, y2))
        length = int(length)
        
        # Top-left corner
        cv2.line(frame, (x1, y1), (x1 + length, y1), color, thickness)
        cv2.line(frame, (x1, y1), (x1, y1 + length), color, thickness)
        # Top-right corner
        cv2.line(frame, (x2, y1), (x2 - length, y1), color, thickness)
        cv2.line(frame, (x2, y1), (x2, y1 + length), color, thickness)
        # Bottom-left corner
        cv2.line(frame, (x1, y2), (x1 + length, y2), color, thickness)
        cv2.line(frame, (x1, y2), (x1, y2 - length), color, thickness)
        # Bottom-right corner
        cv2.line(frame, (x2, y2), (x2 - length, y2), color, thickness)
        cv2.line(frame, (x2, y2), (x2, y2 - length), color, thickness)

    def _draw_text_with_shadow(self, frame, text, org, font_face, font_scale, color, thickness):
        # Draw shadow
        cv2.putText(frame, text, (org[0] + 1, org[1] + 1), font_face, font_scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
        # Draw text
        cv2.putText(frame, text, org, font_face, font_scale, color, thickness, cv2.LINE_AA)


class WorkerData:
    def __init__(self, worker_id, bbox, cls, conf, keypoints, frame_shape, timestamp, heatmap_rows, heatmap_cols):
        self.id = worker_id
        self.first_seen = timestamp
        self.last_seen_time = timestamp
        self.total_time_in_frame = 0.0
        self.is_active_in_frame = True # True if detected in current frame

        self.last_bbox = bbox
        self.last_center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
        self.last_class_id = cls
        self.last_confidence = conf
        self.last_keypoints = keypoints # YOLOv8 Keypoints object

        # Stability buffers
        self.violation_history = deque(maxlen=15)

        # Update persistent PPE status
        self.ppe_status = self._get_ppe_status(cls)
        # Initial state: only set what we see right now
        # Safe only if all required items are confirmed present
        self.ppe_violation = not all(self.ppe_status.values()) or cls in [1, 3, 7, 9, 11]

        self.violations = [] # List of (timestamp, violation_type)
        self.zones_visited = deque([(timestamp, self._get_zone(self.last_center[0], self.last_center[1], frame_shape, heatmap_rows, heatmap_cols))], maxlen=100)
        self.current_zone = self.zones_visited[-1][1]
        self.zone_transitions = [] # List of (timestamp, old_zone, new_zone)

        self.position_history = deque([(timestamp, self.last_center)], maxlen=20)
        self.movement_speed = 0.0 # pixels per second
        self.is_stationary = False
        self.stationary_start_time = None

        self.pose_analysis = {
            "fall_status": "NONE",
            "posture": "UNKNOWN",
            "hand_zones": [],
            "speed_kmh": 0.0,
        }

    def update(self, bbox, cls, conf, keypoints, frame_shape, timestamp, delta_time, heatmap_rows, heatmap_cols):
        self.is_active_in_frame = True
        self.last_seen_time = timestamp
        self.total_time_in_frame += delta_time

        prev_center = self.last_center
        self.last_bbox = bbox
        self.last_center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
        self.last_class_id = cls
        self.last_confidence = conf
        self.last_keypoints = keypoints

        # Cumulatively update PPE status (persistent tracking)
        new_ppe = self._get_ppe_status(cls)
        self.ppe_status.update({k: v for k, v in new_ppe.items() if v is not None})
        
        # Check if current frame is a violation
        instant_violation = not all(self.ppe_status.values()) or cls in [1, 3, 7, 9, 11]
        self.violation_history.append(instant_violation)
        
        # Only trigger violation if it persists in 70% of recent history
        self.ppe_violation = sum(self.violation_history) > (self.violation_history.maxlen * 0.7)

        # Update position history and speed
        self.position_history.append((timestamp, self.last_center))
        if len(self.position_history) > 1:
            dist = sqrt((self.last_center[0] - prev_center[0])**2 + (self.last_center[1] - prev_center[1])**2)
            self.movement_speed = dist / delta_time if delta_time > 0 else 0.0
        else:
            self.movement_speed = 0.0

        # Stationary detection
        if self.movement_speed < 5.0: # Threshold for "stationary" in pixels/sec
            if self.stationary_start_time is None:
                self.stationary_start_time = timestamp
            self.is_stationary = (timestamp - self.stationary_start_time) > 30.0 # 30 seconds
        else:
            self.is_stationary = False
            self.stationary_start_time = None

        # Update zone tracking
        new_zone = self._get_zone(self.last_center[0], self.last_center[1], frame_shape, heatmap_rows, heatmap_cols)
        if new_zone != self.current_zone:
            self.zone_transitions.append((timestamp, self.current_zone, new_zone))
            self.current_zone = new_zone
            self.zones_visited.append((timestamp, new_zone))

    def _get_ppe_status(self, cls_id):
        # Based on the provided class schema
        # 0: Person_With_Hardhat, 1: Person_No_Hardhat
        # 2: Person_With_Vest, 3: Person_No_Vest
        return {
            "helmet": True if cls_id == 0 else False if cls_id == 1 else None,
            "vest": True if cls_id == 2 else False if cls_id == 3 else None,
            "gloves": True if cls_id == 6 else False if cls_id == 7 else None,
            "reflectors": True if cls_id == 8 else False if cls_id == 9 else None,
            "boots": True if cls_id == 10 else False if cls_id == 11 else None,
        }

    def _get_zone(self, cx, cy, frame_shape, heatmap_rows, heatmap_cols):
        h, w, _ = frame_shape
        col = max(0, min(int(cx / w * heatmap_cols), heatmap_cols - 1))
        row = max(0, min(int(cy / h * heatmap_rows), heatmap_rows - 1))
        
        zone_char = chr(ord('A') + row)
        zone_num = col + 1
        return f"{zone_char}{zone_num}"