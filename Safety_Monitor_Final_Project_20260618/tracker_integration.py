import cv2
import numpy as np
import time
from pathlib import Path
from collections import defaultdict

from ultralytics import YOLO

from config import (
    CLASS_NAMES, VIOLATION_CLASS_IDS, MACHINERY_CLASS_IDS,
    IMGSZ, RESTRICTED_ZONE, ALERT_INTERVAL
)
from body_tracker import BodyTracker
from pose_analyzer import PoseAnalyzer
import recognition_overlay as overlay_utils
from movement_alerts import MovementAlerts, SEVERITY_CRITICAL, SEVERITY_HIGH, SEVERITY_MEDIUM, SEVERITY_LOW, SEVERITY_INFO

class SafetyTracker:
    def __init__(self, ppe_model_path: Path, pose_model_path: Path, log_dir: Path, device="cpu"):
        self.ppe_model = YOLO(str(ppe_model_path))
        self.pose_model = YOLO(str(pose_model_path))
        self.device = device

        self.body_tracker = BodyTracker()
        self.pose_analyzer = PoseAnalyzer(pose_model_path, device)
        self.movement_alerts = MovementAlerts(log_dir)

        self.frame_counter = 0
        self.last_pose_results = None # Cache for pose results on skipped frames
        self.last_alert_time = time.time()

        # Calibration factor for speed estimation (pixels/frame to km/h)
        # This needs to be calibrated for your specific camera setup
        # Example: 1 pixel/frame at 30 FPS might be X km/h
        self.calibration_factor = 0.01 # Adjust this value

    def process_frame(self, frame, conf_threshold=0.4):
        self.frame_counter += 1
        current_time = time.time()
        original_frame_shape = frame.shape

        # Resize frame for inference (performance rule)
        resized_frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        h_resized, w_resized, _ = resized_frame.shape

        # 1. Run PPE detection model (every frame)
        ppe_results = self.ppe_model(resized_frame, imgsz=IMGSZ, conf=conf_threshold, verbose=False)[0]

        # 2. Run Pose model (every 2nd frame, cache last result)
        if self.frame_counter % 2 == 0:
            self.last_pose_results = self.pose_model(resized_frame, imgsz=IMGSZ, conf=conf_threshold, verbose=False)[0]
        pose_results = self.last_pose_results

        # Extract machinery bounding boxes for hand proximity detection
        machinery_bboxes_resized = []
        if ppe_results and ppe_results.boxes:
            for box in ppe_results.boxes:
                cls = int(box.cls[0])
                if cls in MACHINERY_CLASS_IDS:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    machinery_bboxes_resized.append((x1, y1, x2, y2))

        # 3. Associate pose keypoints to detected persons by bbox overlap
        # We need to create a combined detections object for the body_tracker
        # The body_tracker expects a YOLOv8 Results object, so we'll pass ppe_results directly
        # and then handle keypoint association within the worker update.
        
        # Update body tracker with PPE detections
        tracked_workers = self.body_tracker.update(ppe_results, resized_frame.shape, current_time)

        # Scale factor for drawing overlays back to original frame size
        scale_x = original_frame_shape[1] / w_resized
        scale_y = original_frame_shape[0] / h_resized

        annotated_frame = frame.copy()
        current_alerts = []
        
        # Draw zone grid (bottom layer)
        overlay_utils.draw_zone_grid(annotated_frame, original_frame_shape, self.body_tracker.heatmap_rows, self.body_tracker.heatmap_cols)

        total_workers = len(tracked_workers)
        safe_workers = 0
        violation_count = 0
        active_zones = set()

        for worker in tracked_workers:
            # Scale bbox back to original frame size for drawing
            x1, y1, x2, y2 = worker.last_bbox
            original_bbox = (int(x1 * scale_x), int(y1 * scale_y), int(x2 * scale_x), int(y2 * scale_y))
            worker.last_bbox = original_bbox # Update worker's bbox to original scale for drawing

            # Scale keypoints if available
            if worker.last_keypoints is not None:
                scaled_kps = worker.last_keypoints.clone() # Create a copy to avoid modifying original
                scaled_kps.xy[0, :, 0] *= scale_x
                scaled_kps.xy[0, :, 1] *= scale_y
                worker.last_keypoints = scaled_kps

            # Scale machinery bboxes for hand proximity
            scaled_machinery_bboxes = [(int(mx1 * scale_x), int(my1 * scale_y), int(mx2 * scale_x), int(my2 * scale_y))
                                       for mx1, my1, mx2, my2 in machinery_bboxes_resized]

            # 4. Run all body analyses
            self.pose_analyzer.analyze_pose(annotated_frame, worker, scaled_machinery_bboxes)
            
            # Update worker speed in km/h
            worker.pose_analysis["speed_kmh"] = worker.movement_speed * self.calibration_factor

            # Generate alerts
            self._generate_worker_alerts(worker, original_frame_shape, current_alerts, annotated_frame)

            # Update stats
            if not worker.ppe_violation:
                safe_workers += 1
            else:
                violation_count += 1
            active_zones.add(worker.current_zone)

            # 5. Draw all overlays in correct Z-order
            # 2. Tracking trails
            overlay_utils.draw_tracking_trail(annotated_frame, worker)
            # 3. Skeleton
            self.pose_analyzer.draw_skeleton(annotated_frame, worker)
            # 4. Bounding boxes with L-corners
            self.body_tracker.draw_boxes(annotated_frame, current_time)
            # 5. PPE icons
            overlay_utils.draw_ppe_icons(annotated_frame, original_bbox, worker.ppe_status)
            # 6. Worker HUD
            overlay_utils.draw_per_worker_hud(annotated_frame, worker, original_bbox, current_time=current_time)

        # Update cumulative session statistics
        self.movement_alerts.log_frame_stats(total_workers, safe_workers)

        # 6.5 Apply Critical Frame Border
        is_critical = any(a['severity'] == SEVERITY_CRITICAL for a in current_alerts) or violation_count > 5
        if is_critical:
            overlay_utils.draw_critical_border(annotated_frame, current_time)

        # 7. Frame HUD (top layer)
        frame_stats = {
            "total_workers": total_workers,
            "safe_workers": safe_workers,
            "violation_count": violation_count,
            "active_zones": sorted(list(active_zones)),
            "incident_count": self.movement_alerts.incident_count,
        }
        overlay_utils.draw_frame_hud(annotated_frame, frame_stats)

        return annotated_frame, current_alerts, frame_stats

    def _generate_worker_alerts(self, worker, frame_shape, current_alerts_list, frame=None):
        # Fall detection
        if worker.pose_analysis["fall_status"] == "FALLEN":
            alert_data = {
                "worker_id": worker.id,
                "alert_type": "Fall detected",
                "severity": SEVERITY_CRITICAL,
                "confidence": worker.last_confidence,
                "frame_number": self.frame_counter,
                "zone_location": worker.current_zone,
                "details": "Worker has fallen down."
            }
            if self.movement_alerts.log_alert(alert_data, frame):
                current_alerts_list.append(alert_data)

        # Stationary detection
        if worker.is_stationary:
            alert_data = {
                "worker_id": worker.id,
                "alert_type": "Stationary for extended period",
                "severity": SEVERITY_MEDIUM,
                "confidence": worker.last_confidence,
                "frame_number": self.frame_counter,
                "zone_location": worker.current_zone,
                "details": f"Worker stationary for {int(time.time() - worker.stationary_start_time)} seconds."
            }
            if self.movement_alerts.log_alert(alert_data, frame):
                current_alerts_list.append(alert_data)

        # PPE Violation
        if worker.ppe_violation:
            violation_mapping = {
                1: "No Hardhat",
                3: "No Vest",
                7: "No Gloves",
                9: "No Reflectors",
                11: "No Boots"
            }
            violation_type = violation_mapping.get(worker.last_class_id, "Required PPE")
            
            alert_data = {
                "worker_id": worker.id,
                "alert_type": f"PPE Violation: {violation_type}",
                "severity": SEVERITY_CRITICAL, # Severity set to CRITICAL to trigger the siren in app.py
                "confidence": worker.last_confidence,
                "frame_number": self.frame_counter,
                "zone_location": worker.current_zone,
                "details": f"Worker detected without required {violation_type.lower()}."
            }
            if self.movement_alerts.log_alert(alert_data, frame):
                current_alerts_list.append(alert_data)

        # Hand proximity to machinery
        if "Hand proximity to machine ⚠" in worker.pose_analysis["hand_zones"]:
            alert_data = {
                "worker_id": worker.id,
                "alert_type": "Hand proximity to machinery",
                "severity": SEVERITY_HIGH,
                "confidence": worker.last_confidence,
                "frame_number": self.frame_counter,
                "zone_location": worker.current_zone,
                "details": "Worker's hand is too close to machinery."
            }
            if self.movement_alerts.log_alert(alert_data, frame):
                current_alerts_list.append(alert_data)

        # Running in facility (speed > threshold)
        if worker.pose_analysis["speed_kmh"] > 10.0: # Example threshold for running
            alert_data = {
                "worker_id": worker.id,
                "alert_type": "Running in facility",
                "severity": SEVERITY_MEDIUM,
                "confidence": worker.last_confidence,
                "frame_number": self.frame_counter,
                "zone_location": worker.current_zone,
                "details": f"Worker running at {worker.pose_analysis['speed_kmh']:.1f} km/h."
            }
            if self.movement_alerts.log_alert(alert_data, frame):
                current_alerts_list.append(alert_data)

        # Overhead work detected
        if "Hands above head" in worker.pose_analysis["hand_zones"] or worker.pose_analysis["posture"] == "REACHING_UP":
            alert_data = {
                "worker_id": worker.id,
                "alert_type": "Overhead work detected",
                "severity": SEVERITY_LOW,
                "confidence": worker.last_confidence,
                "frame_number": self.frame_counter,
                "zone_location": worker.current_zone,
                "details": "Worker performing tasks above head level."
            }
            if self.movement_alerts.log_alert(alert_data, frame):
                current_alerts_list.append(alert_data)

        # Unauthorized zone entry (example, needs actual restricted zone definition)
        # For this example, let's assume zone "C3" is restricted
        if worker.current_zone == "C3" and (worker.last_seen_time - worker.zones_visited[0][0] < 1.0): # Just entered
             alert_data = {
                "worker_id": worker.id,
                "alert_type": "Unauthorized zone entry",
                "severity": SEVERITY_HIGH,
                "confidence": worker.last_confidence,
                "frame_number": self.frame_counter,
                "zone_location": worker.current_zone,
                "details": f"Worker entered restricted zone {worker.current_zone}."
            }
             if self.movement_alerts.log_alert(alert_data, frame):
                current_alerts_list.append(alert_data)

    def get_worker_report(self):
        return {worker.id: worker.__dict__ for worker in self.body_tracker.get_workers()}

    def reset(self):
        self.body_tracker.reset()
        self.movement_alerts.reset()
        self.frame_counter = 0
        self.last_pose_results = None
        self.last_alert_time = time.time()