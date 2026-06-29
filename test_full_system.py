import torch
import numpy as np
import cv2
from pathlib import Path
from body_tracker import BodyTracker
from config import ensure_dirs

def test_pipeline():
    print("Testing System Integration...")
    ensure_dirs()
    
    # 1. Test Frame Processing
    try:
        tracker = BodyTracker(heatmap_rows=3, heatmap_cols=3)
        # Create a dummy frame (640x480)
        frame_shape = (480, 640, 3)
        # Test zone calculation for edge cases
        zone = tracker._get_zone(640, 480, frame_shape)
        print(f"  PASS: Zone edge case (640, 480) -> {zone}")
        
        zone_min = tracker._get_zone(0, 0, frame_shape)
        print(f"  PASS: Zone edge case (0, 0) -> {zone_min}")
    except Exception as e:
        print(f"  FAIL: Tracker math error: {e}")

    # 2. Test Torch Setup
    print(f"  INFO: Torch device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    
    # 3. Test OpenCV L-Corner drawing (clipping test)
    try:
        blank = np.zeros((100, 100, 3), dtype=np.uint8)
        tracker._draw_l_corner_box(blank, -10, -10, 200, 200, (255, 0, 0))
        print("  PASS: Coordinate clipping successful")
    except Exception as e:
        print(f"  FAIL: Coordinate clipping crash: {e}")

if __name__ == "__main__":
    test_pipeline()