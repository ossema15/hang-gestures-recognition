"""
test_mediapipe.py
-----------------
Opens webcam for 5 seconds, prints what MediaPipe detects each frame.
No saving. Run this to verify MediaPipe is working on your machine.

Run: python test_mediapipe.py
"""
import cv2
import mediapipe as mp
import numpy as np
import time

mp_holistic = mp.solutions.holistic
KEY_FACE_INDICES = [1, 33, 61, 199, 263, 291]

def extract_features(results):
    features = []

    left_detected  = results.left_hand_landmarks  is not None
    right_detected = results.right_hand_landmarks is not None
    face_detected  = results.face_landmarks       is not None

    for hand_lms, detected in [(results.left_hand_landmarks,  left_detected),
                                (results.right_hand_landmarks, right_detected)]:
        if detected:
            for lm in hand_lms.landmark:
                features.extend([lm.x, lm.y, lm.z])
        else:
            features.extend([0.0] * 63)

    if face_detected:
        for idx in KEY_FACE_INDICES:
            lm = results.face_landmarks.landmark[idx]
            features.extend([lm.x, lm.y, lm.z])
    else:
        features.extend([0.0] * 18)

    features.extend([float(left_detected), float(right_detected), float(face_detected)])
    return np.array(features, dtype=np.float32)

cap = cv2.VideoCapture(2)
if not cap.isOpened():
    print("ERROR: Cannot open webcam at index 0")
    print("Try: cv2.VideoCapture(2) or cv2.VideoCapture(2)")
    exit(1)

print("Webcam opened OK")
print("Running for 5 seconds — show your hand and face to the camera...\n")

start = time.time()
frame_count = 0
detections = {"left": 0, "right": 0, "face": 0, "nonzero_frames": 0}

with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    refine_face_landmarks=True,
) as holistic:

    while time.time() - start < 5.0:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: cap.read() returned False")
            break

        frame_count += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)

        ldet = results.left_hand_landmarks  is not None
        rdet = results.right_hand_landmarks is not None
        fdet = results.face_landmarks       is not None

        if ldet: detections["left"]  += 1
        if rdet: detections["right"] += 1
        if fdet: detections["face"]  += 1

        feat = extract_features(results)
        if feat.max() > 0:
            detections["nonzero_frames"] += 1

        cv2.imshow("Test — show hand + face", cv2.flip(frame, 1))
        cv2.waitKey(1)

cap.release()
cv2.destroyAllWindows()

print(f"Frames processed : {frame_count}")
print(f"Face detected    : {detections['face']}/{frame_count}  ({detections['face']/max(frame_count,1)*100:.0f}%)")
print(f"Left hand        : {detections['left']}/{frame_count}")
print(f"Right hand       : {detections['right']}/{frame_count}")
print(f"Non-zero feature vectors: {detections['nonzero_frames']}/{frame_count}")

print()
if detections["nonzero_frames"] == 0:
    print("PROBLEM: extract_features() returned all-zeros every frame.")
    print("  → MediaPipe is not detecting anything in your webcam feed.")
    print("  Possible causes:")
    print("  1. Lighting too dim — try near a window or lamp")
    print("  2. Wrong webcam index — try VideoCapture(1) instead of VideoCapture(0)")
    print("  3. Frame is coming in wrong color format")
    print("  4. MediaPipe model files corrupted — try: pip install --force-reinstall mediapipe")
elif detections["face"] == 0:
    print("WARNING: Face never detected. head_nod gestures will have no face features.")
    print("  → Make sure your face is clearly visible and well-lit.")
else:
    print("OK: MediaPipe is detecting correctly.")
    print("Safe to re-collect data with collect_data.py")