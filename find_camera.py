"""
find_camera.py
--------------
Scans all camera indices and saves a snapshot from each active one.
Run: python find_camera.py
Then check which saved image shows your face.
"""
import cv2

print("Scanning camera indices 0-6...\n")

for idx in range(7):
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)  # CAP_DSHOW = Windows DirectShow
    if not cap.isOpened():
        print(f"  [{idx}] not available")
        continue

    # Warm up
    for _ in range(30):
        cap.read()

    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        print(f"  [{idx}] opened but read failed")
        continue

    mean = frame.mean()
    fname = f"cam_{idx}.jpg"
    cv2.imwrite(fname, frame)
    print(f"  [{idx}] shape={frame.shape}  mean={mean:.1f}  → saved {fname}")

print("\nOpen the saved images and find which one shows your face.")
print("That index is your DroidCam. Use it in all scripts.")