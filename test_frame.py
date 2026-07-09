"""
test_frame.py
-------------
Saves a snapshot from your webcam and prints frame stats.
Run: python test_frame.py
Then open frame_test.jpg and check if it looks correct.
"""
import cv2
import numpy as np
import time

# Try index 0 first
for idx in [0, 1, 2]:
    cap = cv2.VideoCapture(idx)
    if cap.isOpened():
        # Warm up — first few frames from some cameras are black
        for _ in range(30):
            cap.read()

        ret, frame = cap.read()
        cap.release()

        if ret and frame is not None:
            print(f"Camera index {idx}:")
            print(f"  Shape : {frame.shape}")
            print(f"  dtype : {frame.dtype}")
            print(f"  min   : {frame.min()}")
            print(f"  max   : {frame.max()}")
            print(f"  mean  : {frame.mean():.1f}")

            if frame.max() == 0:
                print("  !! Frame is completely BLACK — camera may need more warm-up")
            else:
                print("  Frame looks OK")
                cv2.imwrite(f"frame_test_{idx}.jpg", frame)
                print(f"  Saved frame_test_{idx}.jpg — open it and check if it looks correct")

                # Test color conversion
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                print(f"  RGB conversion OK, shape: {rgb.shape}")
        else:
            print(f"Camera index {idx}: cap.read() failed")
    else:
        print(f"Camera index {idx}: not available")
    print()
