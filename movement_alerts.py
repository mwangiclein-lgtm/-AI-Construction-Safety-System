import cv2
import csv
from datetime import datetime
from pathlib import Path
import pandas as pd

# --- Configuration Constants ---
ALERT_LOG_FILENAME = "movement_alerts.csv"

# Alert severities
SEVERITY_CRITICAL = "CRITICAL"
SEVERITY_HIGH = "HIGH"
SEVERITY_MEDIUM = "MEDIUM"
SEVERITY_LOW = "LOW"
SEVERITY_INFO = "INFO"

MAX_RECENT_ALERTS = 10 # Number of recent alerts to display in GUI

class MovementAlerts:
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.alert_log_path = self.log_dir / ALERT_LOG_FILENAME
        self._ensure_log_header()
        self.active_alerts = {} # {worker_id: {alert_type: timestamp}}
        self.session_alerts = [] # Alerts specific to the current run
        self.incident_count = 0
        self.session_total_detections = 0
        self.session_safe_detections = 0

    def _ensure_log_header(self):
        if not self.alert_log_path.exists() or self.alert_log_path.stat().st_size == 0:
            with open(self.alert_log_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "worker_id", "alert_type", "severity",
                    "confidence", "frame_number", "zone_location", "details",
                    "snapshot"
                ])

    def log_alert(self, alert_data: dict, frame=None):
        """
        Logs an alert to the CSV file.
        alert_data should contain:
        - worker_id (str)
        - alert_type (str)
        - severity (str)
        - confidence (float, optional)
        - frame_number (int)
        - zone_location (str)
        - details (str, optional)
        """
        timestamp = datetime.now().isoformat()
        
        # Check for duplicate alerts within a short period (e.g., 5 seconds)
        worker_id = alert_data.get("worker_id", "N/A")
        alert_type = alert_data.get("alert_type", "N/A")
        
        if worker_id not in self.active_alerts:
            self.active_alerts[worker_id] = {}
        
        last_alert_time = self.active_alerts[worker_id].get(alert_type, 0)
        if (datetime.now().timestamp() - last_alert_time) < 5: # Cooldown period
            return False # Alert suppressed

        self.active_alerts[worker_id][alert_type] = datetime.now().timestamp()

        # Capture snapshot for critical violations
        if frame is not None and alert_data.get("severity") == SEVERITY_CRITICAL:
            snap_name = f"crit_{worker_id}_{datetime.now().strftime('%H%M%S')}.jpg"
            snap_path = self.log_dir.parent / "screenshots" / snap_name
            if cv2.imwrite(str(snap_path), frame):
                alert_data["snapshot"] = str(snap_path)

        row = [
            timestamp,
            worker_id,
            alert_type,
            alert_data.get("severity", SEVERITY_INFO),
            f"{alert_data.get('confidence', 'N/A'):.3f}",
            alert_data.get("frame_number", "N/A"),
            alert_data.get("zone_location", "N/A"),
            alert_data.get("details", ""),
            alert_data.get("snapshot", "")
        ]
        with open(self.alert_log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(row)
        
        self.session_alerts.append(alert_data)
        if alert_data.get("severity") in [SEVERITY_CRITICAL, SEVERITY_HIGH]:
            self.incident_count += 1

        return True # Alert logged

    def log_frame_stats(self, total_workers, safe_workers):
        self.session_total_detections += total_workers
        self.session_safe_detections += safe_workers

    def reset(self):
        self.active_alerts = {}
        self.incident_count = 0
        self.session_alerts = []
        self.session_total_detections = 0
        self.session_safe_detections = 0

    def get_violation_summary(self):
        """
        Reads the alert log and provides a summary.
        Returns:
            dict: A dictionary containing:
                - 'total_alerts': total number of alerts
                - 'alert_counts': dict of alert_type -> count
                - 'recent_alerts': list of dicts for the most recent critical/high alerts
        """
        if not self.alert_log_path.exists() or self.alert_log_path.stat().st_size == 0:
            return {
                'total_alerts': 0,
                'alert_counts': {},
                'recent_alerts': []
            }

        df = pd.read_csv(self.alert_log_path)
        total_alerts = len(df)
        alert_counts = df['alert_type'].value_counts().to_dict()

        # Filter for critical/high alerts and get the most recent ones
        recent_alerts_df = df[df['severity'].isin([SEVERITY_CRITICAL, SEVERITY_HIGH])]\
                           .sort_values(by='timestamp', ascending=False)\
                           .head(MAX_RECENT_ALERTS)
        recent_alerts = recent_alerts_df.to_dict(orient='records')

        return {'total_alerts': total_alerts, 'alert_counts': alert_counts, 'recent_alerts': recent_alerts}

    def get_session_stats(self):
        """Returns statistics for the current active session only."""
        if not self.session_alerts:
            return None
            
        types = [a['alert_type'] for a in self.session_alerts]
        counts = Counter(types)
        most_common = counts.most_common(1)[0] if counts else ("None", 0)
        snapshots = [a['snapshot'] for a in self.session_alerts if 'snapshot' in a]
        
        safety_score = (self.session_safe_detections / self.session_total_detections * 100) if self.session_total_detections > 0 else 100.0
        
        critical_alerts = [a for a in self.session_alerts if a.get('severity') == SEVERITY_CRITICAL]
        critical_worker_ids = sorted(list(set(a.get('worker_id', 'N/A') for a in critical_alerts)))

        return {
            "total": len(self.session_alerts),
            "critical": len(critical_alerts),
            "breakdown": dict(counts),
            "top_violation": most_common[0],
            "snapshots": list(set(snapshots))[:5], # Top 5 unique snapshots
            "safety_score": safety_score,
            "critical_workers": critical_worker_ids
        }

from collections import Counter