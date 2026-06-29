import cv2
import time
from pathlib import Path

from tracker_integration import SafetyTracker
from config import LOG_DIR, ensure_dirs

def test_webcam_tracker():
    ensure_dirs()
    
    # --- Configuration ---
    # Ensure these model paths are correct.
    # yolov8s.pt is for PPE detection, yolov8n-pose.pt is for pose estimation.
    # You might need to download yolov8n-pose.pt if not already present.
    # It will be downloaded automatically by ultralytics if not found.
    ppe_model_path = Path("yolov8s.pt") 
    pose_model_path = Path("yolov8n-pose.pt")
    
    # If you have a GPU, set device="0" or "cuda"
    device = "cpu" 
    
    # Initialize the SafetyTracker
    safety_tracker = SafetyTracker(ppe_model_path, pose_model_path, LOG_DIR, device=device)
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    print("Starting webcam feed with Safety Tracker. Press 'q' to quit.")
    
    prev_frame_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        # Process the frame with the SafetyTracker
        annotated_frame, alerts, stats = safety_tracker.process_frame(frame)
        
        # Display FPS
        new_frame_time = time.time()
        fps = 1 / (new_frame_time - prev_frame_time)
        prev_frame_time = new_frame_time
        cv2.putText(annotated_frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        # Display alerts in console
        if alerts:
            for alert in alerts:
                print(f"ALERT: {alert['alert_type']} for {alert['worker_id']} in zone {alert['zone_location']} (Severity: {alert['severity']})")

        # Display the annotated frame
        cv2.imshow("Safety Monitor", annotated_frame)

        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\nWebcam feed stopped.")
    
    # Optional: Print a final worker report
    # print("\n--- Final Worker Report ---")
    # for worker_id, worker_data in safety_tracker.get_worker_report().items():
    #     print(f"Worker {worker_id}: Total time in frame: {worker_data['total_time_in_frame']:.2f}s, Violations: {len(worker_data['violations'])}")

if __name__ == "__main__":
    test_webcam_tracker()