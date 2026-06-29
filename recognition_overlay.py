import cv2
import numpy as np
from config import CLASS_NAMES, VIOLATION_CLASS_IDS

# --- Configuration Constants ---

# Colors (B, G, R)
COLOR_TEXT_MAIN = (252, 250, 248) # TEXT_MAIN from theme.py
COLOR_TEXT_MUTED = (184, 163, 148) # TEXT_MUTED from theme.py
COLOR_ACCENT_BLUE = (248, 189, 56) # ACCENT_BLUE from theme.py
COLOR_ACCENT_GREEN = (94, 197, 34) # ACCENT_GREEN from theme.py
COLOR_ACCENT_RED = (68, 68, 239)   # ACCENT_RED from theme.py
COLOR_AMBER = (11, 158, 245)       # Amber #f59e0b
COLOR_GRID = (100, 100, 100)       # Grey for grid lines

# Drawing parameters
FONT_FACE = cv2.FONT_HERSHEY_SIMPLEX
TEXT_SCALE_HUD = 0.5
TEXT_SCALE_MAIN = 0.6
TEXT_SCALE_WORKER_ID = 0.55
TEXT_SCALE_ALERT = 0.7
TEXT_THICKNESS = 1
TEXT_THICKNESS_ALERT = 2

PPE_ICON_SIZE = 20

def _draw_text_with_shadow(frame, text, org, font_face, font_scale, color, thickness):
    # Draw shadow
    cv2.putText(frame, text, (org[0] + 1, org[1] + 1), font_face, font_scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    # Draw text
    cv2.putText(frame, text, org, font_face, font_scale, color, thickness, cv2.LINE_AA)

def draw_per_worker_hud(frame, worker_data, bbox, current_time=None):
    x1, y1, x2, y2 = bbox
    h_frame, w_frame = frame.shape[:2]

    # Statistics collection
    stats = []

    # 1. Primary Status & Identity
    status_text = '✓ SAFE' if not worker_data.ppe_violation else '✗ UNSAFE'
    status_color = COLOR_ACCENT_GREEN if not worker_data.ppe_violation else COLOR_ACCENT_RED
    stats.append((f"{worker_data.id} | {status_text} | Z:{worker_data.current_zone}", status_color))

    # 2. Confidence Meter placeholder
    stats.append(("METER", COLOR_TEXT_MUTED))

    # 3. Pose and Mobility
    speed_kmh = worker_data.pose_analysis.get("speed_kmh", 0.0)
    posture = worker_data.pose_analysis.get("posture", "UNKNOWN")
    posture_colors = {
        "CROUCHING": COLOR_AMBER,
        "BENDING_OVER": COLOR_AMBER,
        "STANDING": COLOR_ACCENT_GREEN,
        "REACHING_UP": COLOR_ACCENT_BLUE,
        "UNKNOWN": COLOR_TEXT_MUTED
    }
    stats.append((f"👷 {posture} | {speed_kmh:.1f} km/h", posture_colors.get(posture, COLOR_TEXT_MAIN)))

    # 4. Critical Hazards (Fallen / Proximity)
    fall_status = worker_data.pose_analysis.get("fall_status", "NONE")
    if fall_status != "NONE":
        alert_color = COLOR_ACCENT_RED if fall_status == "FALLEN" else COLOR_AMBER
        stats.append((f"⚠ ALERT: {fall_status}", alert_color))

    hand_zones = worker_data.pose_analysis.get("hand_zones", [])
    if hand_zones:
        stats.append((f"✋ {hand_zones[0]}", COLOR_AMBER))

    # 5. Temporal Info
    total_seconds = int(worker_data.total_time_in_frame)
    minutes, seconds = divmod(total_seconds, 60)
    stats.append((f"⏱ Session: {minutes:02d}:{seconds:02d}", COLOR_TEXT_MUTED))

    # HUD Layout Logic
    line_height = 18
    padding = 6
    hud_height = len(stats) * line_height + padding
    hud_width = max(int(x2 - x1), 160)

    # Boundary Check: Flip HUD to bottom if it goes off-screen top
    if y1 - hud_height - 10 > 0:
        hy1, hy2 = int(y1 - hud_height - 5), int(y1 - 5)
    else:
        hy1, hy2 = int(y2 + 5), int(y2 + hud_height + 5)

    hx1 = max(0, int(x1))
    hx2 = min(w_frame, hx1 + hud_width)

    # Draw HUD semi-transparent background
    bg_color = (25, 25, 25)
    bg_alpha = 0.75
    
    # Background Flash Effect for Fall Detection
    if fall_status == "FALLEN" and current_time is not None:
        # Flash at approx 4Hz (every 250ms)
        if int(current_time * 4) % 2 == 0:
            # Use a semi-transparent dark red for the flash
            bg_color = (40, 40, 140) 
            bg_alpha = 0.85

    overlay = frame.copy()
    cv2.rectangle(overlay, (hx1, hy1), (hx2, hy2), bg_color, -1)
    cv2.addWeighted(overlay, bg_alpha, frame, 1 - bg_alpha, 0, frame)

    # Render stats rows
    curr_y = hy1 + line_height
    for text, color in stats:
        if text == "METER":
            draw_confidence_meter(frame, (hx1 + 5, int(curr_y - 12), hx2 - 50, int(curr_y - 2)), worker_data.last_confidence)
        else:
            _draw_text_with_shadow(frame, text, (hx1 + 5, int(curr_y)), FONT_FACE, TEXT_SCALE_HUD, color, TEXT_THICKNESS)
        curr_y += line_height

def draw_critical_border(frame, current_time):
    """Draws a flashing red border around the entire frame."""
    if current_time is None:
        return
    # 4Hz flash (consistent with worker HUD)
    if int(current_time * 4) % 2 == 0:
        h, w = frame.shape[:2]
        # Draw a thick rectangle inside the frame bounds
        cv2.rectangle(frame, (0, 0), (w, h), COLOR_ACCENT_RED, 12)

def draw_frame_hud(frame, stats):
    h, w, _ = frame.shape
    hud_width = 200
    hud_height = 120
    
    hud_x1 = w - hud_width - 10
    hud_y1 = 10
    hud_x2 = w - 10
    hud_y2 = hud_y1 + hud_height
    
    overlay = frame.copy()
    cv2.rectangle(overlay, (hud_x1, hud_y1), (hud_x2, hud_y2), (30, 30, 30), -1) # Dark grey background
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # Text lines
    line_height = 20
    _draw_text_with_shadow(frame, f"WORKERS:    {stats['total_workers']}", (hud_x1 + 5, hud_y1 + line_height), FONT_FACE, TEXT_SCALE_HUD, COLOR_TEXT_MAIN, TEXT_THICKNESS)
    _draw_text_with_shadow(frame, f"SAFE:       {stats['safe_workers']}", (hud_x1 + 5, hud_y1 + line_height * 2), FONT_FACE, TEXT_SCALE_MAIN if stats['safe_workers'] > 0 else TEXT_SCALE_HUD, COLOR_ACCENT_GREEN, TEXT_THICKNESS)
    _draw_text_with_shadow(frame, f"VIOLATIONS: {stats['violation_count']}", (hud_x1 + 5, hud_y1 + line_height * 3), FONT_FACE, TEXT_SCALE_MAIN if stats['violation_count'] > 0 else TEXT_SCALE_HUD, COLOR_ACCENT_RED, TEXT_THICKNESS)
    _draw_text_with_shadow(frame, f"ZONES:      {', '.join(stats['active_zones'])}", (hud_x1 + 5, hud_y1 + line_height * 4), FONT_FACE, TEXT_SCALE_HUD, COLOR_TEXT_MUTED, TEXT_THICKNESS)
    _draw_text_with_shadow(frame, f"INCIDENTS:  {stats['incident_count']}", (hud_x1 + 5, hud_y1 + line_height * 5), FONT_FACE, TEXT_SCALE_HUD, COLOR_ACCENT_RED, TEXT_THICKNESS)

def draw_tracking_trail(frame, worker_data):
    if len(worker_data.position_history) < 2:
        return

    # Determine trail color based on safety status
    trail_color = COLOR_ACCENT_GREEN if not worker_data.ppe_violation else COLOR_ACCENT_RED

    for i, (timestamp, pos) in enumerate(worker_data.position_history):
        if i == 0: continue
        
        # Fade from bright to transparent
        alpha = (i / len(worker_data.position_history)) * 0.8 + 0.2 # 20% to 100% opacity
        
        overlay = frame.copy()
        cv2.circle(overlay, pos, 2, trail_color, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

def draw_ppe_icons(frame, bbox, ppe_status):
    x1, y1, x2, y2 = bbox
    
    # Helmet icon position (top-center of bbox)
    helmet_x = x1 + (x2 - x1) // 2 - PPE_ICON_SIZE // 2
    helmet_y = y1 + 5
    
    # Vest icon position (mid-left of bbox)
    vest_x = x1 + 5
    vest_y = y1 + (y2 - y1) // 2 - PPE_ICON_SIZE // 2

    # Draw helmet icon
    if ppe_status['helmet']:
        cv2.circle(frame, (helmet_x + PPE_ICON_SIZE // 2, helmet_y + PPE_ICON_SIZE // 2), PPE_ICON_SIZE // 2, COLOR_ACCENT_GREEN, -1)
        cv2.putText(frame, "✓", (helmet_x + 3, helmet_y + PPE_ICON_SIZE - 4), FONT_FACE, 0.6, (0,0,0), 1, cv2.LINE_AA)
    else:
        cv2.circle(frame, (helmet_x + PPE_ICON_SIZE // 2, helmet_y + PPE_ICON_SIZE // 2), PPE_ICON_SIZE // 2, COLOR_ACCENT_RED, -1)
        cv2.putText(frame, "✗", (helmet_x + 3, helmet_y + PPE_ICON_SIZE - 4), FONT_FACE, 0.6, (0,0,0), 1, cv2.LINE_AA)

    # Draw vest icon
    if ppe_status['vest']:
        cv2.circle(frame, (vest_x + PPE_ICON_SIZE // 2, vest_y + PPE_ICON_SIZE // 2), PPE_ICON_SIZE // 2, COLOR_ACCENT_GREEN, -1)
        cv2.putText(frame, "✓", (vest_x + 3, vest_y + PPE_ICON_SIZE - 4), FONT_FACE, 0.6, (0,0,0), 1, cv2.LINE_AA)
    else:
        cv2.circle(frame, (vest_x + PPE_ICON_SIZE // 2, vest_y + PPE_ICON_SIZE // 2), PPE_ICON_SIZE // 2, COLOR_ACCENT_RED, -1)
        cv2.putText(frame, "✗", (vest_x + 3, vest_y + PPE_ICON_SIZE - 4), FONT_FACE, 0.6, (0,0,0), 1, cv2.LINE_AA)

    # 3. Boots/Gloves Indicators
    bottom_center_x = x1 + (x2 - x1) // 2
    if ppe_status.get('gloves') is not None:
        color = COLOR_ACCENT_GREEN if ppe_status['gloves'] else COLOR_ACCENT_RED
        cv2.circle(frame, (x2 - 10, y1 + 10), 6, color, -1)
        cv2.putText(frame, "G", (x2 - 14, y1 + 14), FONT_FACE, 0.35, (0,0,0), 1)

    if ppe_status.get('boots') is not None:
        color = COLOR_ACCENT_GREEN if ppe_status['boots'] else COLOR_ACCENT_RED
        cv2.circle(frame, (bottom_center_x, y2 - 10), 6, color, -1)
        cv2.putText(frame, "B", (bottom_center_x - 4, y2 - 6), FONT_FACE, 0.35, (0,0,0), 1)

    if ppe_status.get('reflectors') is not None:
        color = COLOR_ACCENT_BLUE if ppe_status['reflectors'] else COLOR_ACCENT_RED
        cv2.circle(frame, (x1 + 10, y2 - 10), 6, color, -1)
        cv2.putText(frame, "R", (x1 + 6, y2 - 6), FONT_FACE, 0.35, (0,0,0), 1)

def draw_confidence_meter(frame, rect_coords, confidence):
    x1, y1, x2, y2 = rect_coords
    bar_width = x2 - x1
    fill_width = int(bar_width * confidence)
    
    # Background bar
    cv2.rectangle(frame, (x1, y1), (x2, y2), (50, 50, 50), -1)
    
    # Filled bar
    if confidence > 0.8:
        color = COLOR_ACCENT_GREEN
    elif confidence > 0.5:
        color = COLOR_AMBER
    else:
        color = COLOR_ACCENT_RED
        
    cv2.rectangle(frame, (x1, y1), (x1 + fill_width, y2), color, -1)
    
    # Text percentage
    _draw_text_with_shadow(frame, f"{int(confidence*100)}%", (x2 + 5, y2 - 2), FONT_FACE, TEXT_SCALE_HUD, COLOR_TEXT_MAIN, TEXT_THICKNESS)

def draw_danger_circle(frame, bbox):
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    radius = max((x2 - x1), (y2 - y1)) // 2 + 10 # Slightly larger than bbox
    
    overlay = frame.copy()
    cv2.circle(overlay, (center_x, center_y), radius, COLOR_ACCENT_RED, -1)
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
    cv2.circle(frame, (center_x, center_y), radius, COLOR_ACCENT_RED, 2)

def draw_alert_text(frame, text, position, color=COLOR_ACCENT_RED):
    _draw_text_with_shadow(frame, text, position, FONT_FACE, TEXT_SCALE_ALERT, color, TEXT_THICKNESS_ALERT)

def draw_zone_grid(frame, frame_shape, heatmap_rows, heatmap_cols):
    h, w, _ = frame_shape
    
    overlay = frame.copy()
    # Draw horizontal lines
    for i in range(1, heatmap_rows):
        y = int(i * h / heatmap_rows)
        cv2.line(overlay, (0, y), (w, y), COLOR_GRID, 1, cv2.LINE_AA)
    # Draw vertical lines
    for i in range(1, heatmap_cols):
        x = int(i * w / heatmap_cols)
        cv2.line(overlay, (x, 0), (x, h), COLOR_GRID, 1, cv2.LINE_AA)
    
    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame) # 20% opacity

    # Draw zone labels
    for row in range(heatmap_rows):
        for col in range(heatmap_cols):
            x_center = int((col + 0.5) * w / heatmap_cols)
            y_center = int((row + 0.5) * h / heatmap_rows)
            zone_char = chr(ord('A') + row)
            zone_num = col + 1
            zone_label = f"{zone_char}{zone_num}"
            
            text_size = cv2.getTextSize(zone_label, FONT_FACE, TEXT_SCALE_HUD, TEXT_THICKNESS)[0]
            text_x = x_center - text_size[0] // 2
            text_y = y_center + text_size[1] // 2
            
            _draw_text_with_shadow(frame, zone_label, (text_x, text_y), FONT_FACE, TEXT_SCALE_HUD, COLOR_GRID, TEXT_THICKNESS)