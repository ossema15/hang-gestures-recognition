"""
collect_data.py  (v2)
---------------------
Records gesture samples from webcam using MediaPipe Holistic.
Feature vector: 147 values (144 landmarks + 3 detection flags).

Usage:
    python collect_data.py --gesture thumbs_up  --samples 200
    python collect_data.py --gesture head_nod   --samples 200
    python collect_data.py --gesture idle       --samples 300

Controls:
    SPACE  → start / pause recording
    Q      → save and quit
"""

import cv2
import mediapipe as mp
import numpy as np
import argparse
import os

mp_holistic = mp.solutions.holistic
mp_drawing  = mp.solutions.drawing_utils

KEY_FACE_INDICES = [1, 33, 61, 199, 263, 291]


def extract_features(results):
    """
    Returns a 147-dim vector:
      [0:63]   left  hand landmarks (21 × xyz), zeros if not detected
      [63:126] right hand landmarks (21 × xyz), zeros if not detected
      [126:144] 6 face key points   (6  × xyz), zeros if not detected
      [144]    left  hand detected flag  (0 or 1)
      [145]    right hand detected flag  (0 or 1)
      [146]    face  detected flag       (0 or 1)
    """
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

    # Detection flags — critical for separating zero-padding from real zeros
    features.extend([float(left_detected), float(right_detected), float(face_detected)])

    return np.array(features, dtype=np.float32)  # shape: (147,)


def collect(gesture_name: str, n_samples: int, output_dir: str = "data/raw"):
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{gesture_name}.npy")

    cap = cv2.VideoCapture(2)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    collected = []
    recording = False

    print(f"\n[INFO] Collecting '{gesture_name}' — target: {n_samples} samples")
    print("       SPACE = start/pause   |   Q = save & quit\n")

    # Tips per gesture
    TIPS = {
        "head_nod":   "TIP: Nod slowly up-down. Keep hands OUT of frame.",
        "head_shake": "TIP: Shake slowly left-right. Keep hands OUT of frame.",
        "idle":       "TIP: Sit naturally. Mix: hands visible, not visible, looking around.",
    }
    tip = TIPS.get(gesture_name, "")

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

            # Draw landmarks
            mp_drawing.draw_landmarks(frame, results.left_hand_landmarks,
                                      mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(frame, results.right_hand_landmarks,
                                      mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(
                frame, results.face_landmarks,
                mp_holistic.FACEMESH_CONTOURS,
                mp_drawing.DrawingSpec(color=(0,255,0), thickness=1, circle_radius=1),
                mp_drawing.DrawingSpec(color=(0,128,0), thickness=1),
            )

            # Detection status
            h, w = frame.shape[:2]
            det_str = "  ".join([
                f"L:{'✓' if results.left_hand_landmarks  else '✗'}",
                f"R:{'✓' if results.right_hand_landmarks else '✗'}",
                f"F:{'✓' if results.face_landmarks       else '✗'}",
            ])
            cv2.putText(frame, det_str, (10, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)

            if recording:
                feat = extract_features(results)
                collected.append(feat)

            status = "● REC" if recording else "■ PAUSED"
            color  = (0, 0, 220) if recording else (180, 180, 180)
            cv2.putText(frame, f"{status}  {len(collected)}/{n_samples}",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            cv2.putText(frame, f"Gesture: {gesture_name}",
                        (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            if tip:
                cv2.putText(frame, tip, (10, h - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)

            if len(collected) >= n_samples:
                cv2.putText(frame, "Done! Press Q to save.",
                            (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,220,0), 2)
                recording = False

            cv2.imshow("Collect Data", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(' ') and len(collected) < n_samples:
                recording = not recording
            elif key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

    if collected:
        arr = np.array(collected)
        if os.path.exists(out_path):
            existing = np.load(out_path)
            # Handle v1 files (144 features) — upgrade them
            if existing.shape[1] == 144:
                lf = (existing[:, 0:63]  != 0).any(axis=1).astype(np.float32).reshape(-1,1)
                rf = (existing[:, 63:126] != 0).any(axis=1).astype(np.float32).reshape(-1,1)
                ff = (existing[:, 126:]  != 0).any(axis=1).astype(np.float32).reshape(-1,1)
                existing = np.hstack([existing, lf, rf, ff])
            arr = np.vstack([existing, arr])
        np.save(out_path, arr)
        print(f"[SAVED] {len(arr)} samples → {out_path}")
    else:
        print("[WARN] No samples collected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gesture", required=True)
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()
    collect(args.gesture, args.samples)