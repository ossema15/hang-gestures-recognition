"""
live_inference.py  (v2)
-----------------------
Real-time gesture recognition. Loads feature_dim from models/ to auto-detect
whether model was trained with v1 (144) or v2 (147) features.

Usage:
    python live_inference.py
    python live_inference.py --confidence 0.75 --smooth 12
"""

import cv2
import mediapipe as mp
import numpy as np
import joblib
import argparse
import os
import time
from collections import deque, Counter

mp_holistic = mp.solutions.holistic
mp_drawing  = mp.solutions.drawing_utils
KEY_FACE_INDICES = [1, 33, 61, 199, 263, 291]

MODEL_DIR = "models"


def load_model():
    for fname in ["gesture_clf.joblib", "scaler.joblib", "label_encoder.joblib"]:
        p = os.path.join(MODEL_DIR, fname)
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing '{p}'. Run train.py first.")

    clf     = joblib.load(os.path.join(MODEL_DIR, "gesture_clf.joblib"))
    scaler  = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))

    # Detect feature version
    dim_path = os.path.join(MODEL_DIR, "feature_dim.npy")
    feature_dim = int(np.load(dim_path)[0]) if os.path.exists(dim_path) else 144

    print(f"[INFO] Model loaded. Classes: {list(encoder.classes_)}")
    print(f"[INFO] Feature dim: {feature_dim}")
    return clf, scaler, encoder, feature_dim


def extract_features(results, feature_dim):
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

    if feature_dim == 147:
        features.extend([float(left_detected), float(right_detected), float(face_detected)])

    return np.array(features, dtype=np.float32)


class Smoother:
    def __init__(self, window=10):
        self.buf = deque(maxlen=window)

    def update(self, label, conf):
        self.buf.append((label, conf))

    def get(self):
        if not self.buf:
            return "—", 0.0
        labels = [x[0] for x in self.buf]
        top    = Counter(labels).most_common(1)[0][0]
        avg    = np.mean([x[1] for x in self.buf if x[0] == top])
        return top, avg


def draw_hud(frame, gesture, confidence, fps, threshold):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 95), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    bar_w     = int((w - 40) * min(confidence, 1.0))
    bar_color = (0, 210, 80) if confidence >= threshold else (80, 80, 200)
    cv2.rectangle(frame, (20, 65), (20 + bar_w, 82), bar_color, -1)
    cv2.rectangle(frame, (20, 65), (w - 20, 82), (100, 100, 100), 1)

    label_text = gesture if confidence >= threshold else "—"
    cv2.putText(frame, label_text,
                (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255,255,255), 2)
    cv2.putText(frame, f"{confidence*100:.0f}%",
                (w - 85, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.9, bar_color, 2)
    cv2.putText(frame, f"FPS {fps:.0f}",
                (w - 100, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160,160,160), 1)
    cv2.putText(frame, "Q = quit",
                (20, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140,140,140), 1)


def run(confidence_threshold=0.65, smooth_window=10):
    clf, scaler, encoder, feature_dim = load_model()
    smoother = Smoother(window=smooth_window)

    cap = cv2.VideoCapture(2)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    prev_time = time.time()
    print("[INFO] Press Q in the window to quit.")

    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        refine_face_landmarks=True,
    ) as holistic:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame   = cv2.flip(frame, 1)
            rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)

            # Landmarks
            mp_drawing.draw_landmarks(
                frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(255,180,0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255,120,0), thickness=2),
            )
            mp_drawing.draw_landmarks(
                frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0,180,255), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(0,120,255), thickness=2),
            )
            mp_drawing.draw_landmarks(
                frame, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
                mp_drawing.DrawingSpec(color=(0,200,100), thickness=1, circle_radius=1),
                mp_drawing.DrawingSpec(color=(0,100,50),  thickness=1),
            )

            feat        = extract_features(results, feature_dim).reshape(1, -1)
            feat_scaled = scaler.transform(feat)
            proba       = clf.predict_proba(feat_scaled)[0]
            idx         = np.argmax(proba)

            smoother.update(encoder.classes_[idx], proba[idx])
            label, conf = smoother.get()

            now       = time.time()
            fps       = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            draw_hud(frame, label, conf, fps, confidence_threshold)
            cv2.imshow("Gesture Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--confidence", type=float, default=0.65)
    parser.add_argument("--smooth",     type=int,   default=10)
    args = parser.parse_args()
    run(confidence_threshold=args.confidence, smooth_window=args.smooth)