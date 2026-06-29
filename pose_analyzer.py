import cv2
import numpy as np
from math import degrees, atan2, sqrt

from collections import deque
# --- Configuration Constants ---

# COCO Keypoint indices
NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR = 0, 1, 2, 3, 4
LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST = 5, 6, 7, 8, 9, 10
LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE = 11, 12, 13, 14, 15, 16

# Skeleton connections (pairs of keypoint indices)
SKELETON_CONNECTIONS = [
    (NOSE, LEFT_EYE), (NOSE, RIGHT_EYE), (LEFT_EYE, LEFT_EAR), (RIGHT_EYE, RIGHT_EAR), # Head
    (LEFT_SHOULDER, RIGHT_SHOULDER), (LEFT_HIP, RIGHT_HIP), # Torso
    (LEFT_SHOULDER, LEFT_ELBOW), (LEFT_ELBOW, LEFT_WRIST), # Left Arm
    (RIGHT_SHOULDER, RIGHT_ELBOW), (RIGHT_ELBOW, RIGHT_WRIST), # Right Arm
    (LEFT_SHOULDER, LEFT_HIP), (RIGHT_SHOULDER, RIGHT_HIP), # Body connection
    (LEFT_HIP, LEFT_KNEE), (LEFT_KNEE, LEFT_ANKLE), # Left Leg
    (RIGHT_HIP, RIGHT_KNEE), (RIGHT_KNEE, RIGHT_ANKLE) # Right Leg
]

# Keypoint confidence threshold for drawing
KP_CONF_THRESHOLD = 0.5

# Colors (B, G, R)
COLOR_UPPER_BODY = (255, 191, 0)  # Cyan blue #00bfff
COLOR_LOWER_BODY = (237, 58, 124) # Purple #7c3aed
COLOR_TORSO = (255, 255, 255)     # White

# Drawing parameters
JOINT_RADIUS = 3
LINE_THICKNESS = 2

class PoseAnalyzer:
    def __init__(self, pose_model_path, device):
        from ultralytics import YOLO
        self.pose_model = YOLO(str(pose_model_path))
        self.device = device
        self.last_keypoints_history = {} # {worker_id: deque(keypoints_data, maxlen=N)} for velocity
        self.fall_detection_history = {} # {worker_id: deque(fall_status, maxlen=3)}

    def analyze_pose(self, frame, worker_data, machinery_bboxes=None):
        keypoints = worker_data.last_keypoints
        if keypoints is None or keypoints.shape[1] < 17: # Ensure 17 keypoints are present
            worker_data.pose_analysis["posture"] = "NO_POSE_DATA"
            return

        # Keypoints are (N, 17, 3) where N is number of persons, 3 is (x, y, conf)
        # We expect keypoints for a single person here, so take the first one
        kps = keypoints[0].cpu().numpy() if hasattr(keypoints, 'cpu') else keypoints[0]

        # Update keypoint history for velocity calculation
        if worker_data.id not in self.last_keypoints_history:
            self.last_keypoints_history[worker_data.id] = deque(maxlen=5) # Store last 5 frames
        self.last_keypoints_history[worker_data.id].append(kps)

        # --- Fall Detection ---
        fall_methods_triggered = 0
        
        # Method 1: Aspect ratio of bounding box
        x1, y1, x2, y2 = worker_data.last_bbox
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        if bbox_h > 0 and bbox_w > 0 and (bbox_h / bbox_w < 0.8): # Height < 80% of width
            fall_methods_triggered += 1

        # Method 2: Pose angle (shoulder-to-hip vector)
        left_shoulder = self._get_keypoint_coords(kps, LEFT_SHOULDER)
        right_shoulder = self._get_keypoint_coords(kps, RIGHT_SHOULDER)
        left_hip = self._get_keypoint_coords(kps, LEFT_HIP)
        right_hip = self._get_keypoint_coords(kps, RIGHT_HIP)

        if all(p is not None for p in [left_shoulder, right_shoulder, left_hip, right_hip]):
            # Average shoulder and hip points
            shoulder_center = ((left_shoulder[0] + right_shoulder[0]) / 2, (left_shoulder[1] + right_shoulder[1]) / 2)
            hip_center = ((left_hip[0] + right_hip[0]) / 2, (left_hip[1] + right_hip[1]) / 2)
            
            # Vector from hip to shoulder
            vec_x = shoulder_center[0] - hip_center[0]
            vec_y = shoulder_center[1] - hip_center[1]
            
            # Angle with vertical axis (y-axis)
            angle = degrees(atan2(abs(vec_x), abs(vec_y))) # abs(vec_x) for angle with vertical
            if angle > 45: # If body is tilted more than 45 degrees from vertical
                fall_methods_triggered += 1

        # Define ankle and knee keypoints before use in posture analysis
        left_ankle = self._get_keypoint_coords(kps, LEFT_ANKLE)
        right_ankle = self._get_keypoint_coords(kps, RIGHT_ANKLE)
        left_knee = self._get_keypoint_coords(kps, LEFT_KNEE)
        right_knee = self._get_keypoint_coords(kps, RIGHT_KNEE)

        # Method 3: Keypoint velocity (vertical speed of center)
        if len(self.last_keypoints_history[worker_data.id]) >= 2:
            prev_kps = self.last_keypoints_history[worker_data.id][-2]
            current_kps = self.last_keypoints_history[worker_data.id][-1]
            
            # Estimate body center from hip/shoulder
            # Ensure keypoints are valid before accessing index 1 (y-coordinate)
            if all(kp[2] > KP_CONF_THRESHOLD for kp in [prev_kps[LEFT_HIP], prev_kps[RIGHT_HIP], prev_kps[LEFT_SHOULDER], prev_kps[RIGHT_SHOULDER], current_kps[LEFT_HIP], current_kps[RIGHT_HIP], current_kps[LEFT_SHOULDER], current_kps[RIGHT_SHOULDER]]):
                prev_center_y = (prev_kps[LEFT_HIP, 1] + prev_kps[RIGHT_HIP, 1] + prev_kps[LEFT_SHOULDER, 1] + prev_kps[RIGHT_SHOULDER, 1]) / 4
                current_center_y = (current_kps[LEFT_HIP, 1] + current_kps[RIGHT_HIP, 1] + current_kps[LEFT_SHOULDER, 1] + current_kps[RIGHT_SHOULDER, 1]) / 4
                vertical_speed = abs(current_center_y - prev_center_y) # pixels per frame
            else: vertical_speed = 0.0
            if vertical_speed > 20: # Threshold for rapid vertical movement (e.g., falling)
                fall_methods_triggered += 1

        if worker_data.id not in self.fall_detection_history:
            self.fall_detection_history[worker_data.id] = deque(maxlen=3)
        self.fall_detection_history[worker_data.id].append(fall_methods_triggered >= 2)
        
        if sum(self.fall_detection_history[worker_data.id]) >= 2: # 2 out of last 3 frames agree
            worker_data.pose_analysis["fall_status"] = "FALLEN"
        elif fall_methods_triggered >= 2:
            worker_data.pose_analysis["fall_status"] = "FALLING"
        else:
            worker_data.pose_analysis["fall_status"] = "NONE"

        # --- Posture Analysis ---
        posture = "UNKNOWN"
        if all(p is not None for p in [left_ankle, right_ankle, left_hip, right_hip, left_knee, right_knee]):
            # Standing: ankles below hips, spine roughly vertical
            if (left_ankle[1] > left_hip[1] and right_ankle[1] > right_hip[1] and
                abs(shoulder_center[0] - hip_center[0]) < 20): # Small horizontal displacement
                posture = "STANDING"
            
            # Crouching: knees above ankle midpoint
            elif (left_knee[1] < (left_ankle[1] + left_hip[1]) / 2 and
                  right_knee[1] < (right_ankle[1] + right_hip[1]) / 2):
                posture = "CROUCHING"
            
            # Bending over: hip angle < 90 from vertical (more horizontal)
            # This is a simplification, a more robust check would involve 3D pose or more keypoints
            elif hip_center[1] < shoulder_center[1] and angle > 60: # Hip is higher than shoulder, and body tilted
                posture = "BENDING_OVER"

        # Reaching up: wrists above shoulders
        left_wrist = self._get_keypoint_coords(kps, LEFT_WRIST)
        right_wrist = self._get_keypoint_coords(kps, RIGHT_WRIST)
        if all(p is not None for p in [left_wrist, right_wrist, left_shoulder, right_shoulder]):
            if (left_wrist[1] < left_shoulder[1] and left_wrist[2] > KP_CONF_THRESHOLD) or \
               (right_wrist[1] < right_shoulder[1] and right_wrist[2] > KP_CONF_THRESHOLD):
                posture = "REACHING_UP"

        worker_data.pose_analysis["posture"] = posture

        # --- Hand/Arm Zone Detection ---
        worker_data.pose_analysis["hand_zones"] = []
        if left_wrist is not None and left_wrist[2] > KP_CONF_THRESHOLD:
            if left_wrist[1] < kps[NOSE, 1] and kps[NOSE, 2] > KP_CONF_THRESHOLD: # Wrist above nose
                worker_data.pose_analysis["hand_zones"].append("Hands near head")
            elif left_wrist[1] > kps[LEFT_SHOULDER, 1] and left_wrist[1] < kps[LEFT_HIP, 1]: # Wrist between shoulder and hip
                worker_data.pose_analysis["hand_zones"].append("Hands at chest/waist level")
            
            # Hand near machinery bbox
            if machinery_bboxes:
                for m_bbox in machinery_bboxes:
                    if self._is_point_in_bbox((left_wrist[0], left_wrist[1]), m_bbox):
                        worker_data.pose_analysis["hand_zones"].append("Hand proximity to machine ⚠")
                        break

        if right_wrist is not None and right_wrist[2] > KP_CONF_THRESHOLD:
            if right_wrist[1] < kps[NOSE, 1] and kps[NOSE, 2] > KP_CONF_THRESHOLD:
                worker_data.pose_analysis["hand_zones"].append("Hands near head")
            elif right_wrist[1] > kps[RIGHT_SHOULDER, 1] and right_wrist[1] < kps[RIGHT_HIP, 1]:
                worker_data.pose_analysis["hand_zones"].append("Hands at chest/waist level")
            
            if machinery_bboxes:
                for m_bbox in machinery_bboxes:
                    if self._is_point_in_bbox((right_wrist[0], right_wrist[1]), m_bbox):
                        worker_data.pose_analysis["hand_zones"].append("Hand proximity to machine ⚠")
                        break

    def draw_skeleton(self, frame, worker_data):
        keypoints = worker_data.last_keypoints
        if keypoints is None or keypoints.shape[1] < 17:
            return
        
        kps = keypoints[0].cpu().numpy() if hasattr(keypoints, 'cpu') else keypoints[0]

        # Draw connections
        for p1_idx, p2_idx in SKELETON_CONNECTIONS:
            p1 = self._get_keypoint_coords(kps, p1_idx)
            p2 = self._get_keypoint_coords(kps, p2_idx)

            if p1 and p2 and p1[2] > KP_CONF_THRESHOLD and p2[2] > KP_CONF_THRESHOLD:
                color = COLOR_TORSO # Default for torso
                if p1_idx in [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP] and \
                   p2_idx in [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]:
                    color = COLOR_TORSO # Torso lines
                elif p1_idx <= RIGHT_WRIST or p2_idx <= RIGHT_WRIST:
                    color = COLOR_UPPER_BODY # Upper body limbs
                else:
                    color = COLOR_LOWER_BODY # Lower body limbs
                
                # Faded for low confidence
                alpha = 1.0
                if p1[2] < KP_CONF_THRESHOLD or p2[2] < KP_CONF_THRESHOLD:
                    alpha = 0.3
                
                overlay = frame.copy()
                cv2.line(overlay, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, LINE_THICKNESS, cv2.LINE_AA)
                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # Draw keypoints
        for i in range(kps.shape[0]):
            x, y, conf = kps[i]
            if conf > KP_CONF_THRESHOLD:
                color = COLOR_UPPER_BODY if i <= RIGHT_WRIST else COLOR_LOWER_BODY
                
                alpha = 1.0
                if conf < KP_CONF_THRESHOLD:
                    alpha = 0.3

                overlay = frame.copy()
                cv2.circle(overlay, (int(x), int(y)), JOINT_RADIUS, color, -1, cv2.LINE_AA)
                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    def _get_keypoint_coords(self, kps, idx):
        if idx < kps.shape[0]:
            x, y, conf = kps[idx]
            return (x, y, conf)
        return None

    def _calculate_angle(self, p1, p2, p3):
        # Calculate angle between three points (p2 is the vertex)
        if not all(p is not None for p in [p1, p2, p3]):
            return None
        
        v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
        v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
        
        dot_product = np.dot(v1, v2)
        magnitude_v1 = np.linalg.norm(v1)
        magnitude_v2 = np.linalg.norm(v2)
        
        if magnitude_v1 == 0 or magnitude_v2 == 0:
            return None
            
        angle_rad = np.arccos(dot_product / (magnitude_v1 * magnitude_v2))
        return degrees(angle_rad)

    def _is_point_in_bbox(self, point, bbox):
        px, py = point
        x1, y1, x2, y2 = bbox
        return x1 <= px <= x2 and y1 <= py <= y2