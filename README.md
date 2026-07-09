# Real-Time Gesture Recognition

Train and run a custom gesture classifier from your webcam using [MediaPipe Holistic](https://developers.google.com/mediapipe/solutions/vision/holistic_landmarker) for landmark extraction and a scikit-learn neural network for classification.

The pipeline is intentionally simple: collect labeled samples, train a model, then run live inference — no GPU required.

## Features

- **Custom gestures** — define any gesture class by name (`thumbs_up`, `head_nod`, `idle`, etc.)
- **147-dimensional feature vectors** — hand, face, and detection flags from MediaPipe Holistic
- **Real-time inference** — confidence threshold and temporal smoothing to reduce flicker
- **Diagnostic tools** — scripts to verify your camera, MediaPipe, and training data before you commit time to collection

## How It Works

```mermaid
flowchart LR
    A[Webcam] --> B[MediaPipe Holistic]
    B --> C[Feature Extraction<br/>147 values]
    C --> D{Mode}
    D -->|collect_data.py| E[Save .npy samples]
    D -->|live_inference.py| F[MLP Classifier]
    E --> G[train.py]
    G --> H[models/]
    H --> F
    F --> I[Gesture Label + Confidence]
```

### Feature vector (147 values)

| Index | Content |
|-------|---------|
| 0–62 | Left hand landmarks (21 × x, y, z) — zeros if not detected |
| 63–125 | Right hand landmarks (21 × x, y, z) — zeros if not detected |
| 126–143 | 6 face key points (6 × x, y, z) — zeros if not detected |
| 144 | Left hand detected flag (0 or 1) |
| 145 | Right hand detected flag (0 or 1) |
| 146 | Face detected flag (0 or 1) |

The three detection flags (v2) help the model distinguish "landmark at zero because not detected" from "landmark genuinely at zero".

## Requirements

- Python 3.11
- Webcam (built-in, USB, or phone via DroidCam / similar)
- Windows, macOS, or Linux

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO

python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

> **Windows note:** `matplotlib==3.9.1` has no pre-built wheel and requires a C++ compiler to build from source. This project pins `matplotlib==3.9.1.post1`, which installs without a compiler.

## Quick Start

### 1. Verify your setup

Run these in order before collecting data:

```bash
# Find which camera index shows your face
python find_camera.py

# Save a test frame and check color/format
python test_frame.py

# Confirm MediaPipe detects hands and face (5-second test)
python test_mediapipe.py
```

### 2. Set your camera index

Several scripts use `cv2.VideoCapture(2)` by default. After running `find_camera.py`, update the index in these files if yours is different:

- `collect_data.py` (line 70)
- `live_inference.py` (line 117)
- `test_mediapipe.py` (line 42)

### 3. Collect training data

Record samples for each gesture class. Use descriptive snake_case names — the filename becomes the class label.

```bash
python collect_data.py --gesture thumbs_up  --samples 200
python collect_data.py --gesture head_nod   --samples 200
python collect_data.py --gesture head_shake --samples 200
python collect_data.py --gesture idle       --samples 300
```

**Controls during collection:**

| Key | Action |
|-----|--------|
| `SPACE` | Start / pause recording |
| `Q` | Save and quit |

Samples are saved to `data/raw/<gesture_name>.npy`. Re-running the same gesture appends to the existing file.

**Collection tips:**

| Gesture | Tip |
|---------|-----|
| `head_nod` | Nod slowly up-down; keep hands out of frame |
| `head_shake` | Shake slowly left-right; keep hands out of frame |
| `idle` | Sit naturally — vary hand visibility and head position |

### 4. Inspect your data (optional)

```bash
python diagnose.py
```

This reports zero-heavy columns, detection flag rates, and whether classes look separable in feature space.

### 5. Train the model

```bash
python train.py
```

Custom hyperparameters:

```bash
python train.py --hidden 256 128 64 --epochs 1000
```

Outputs saved to `models/`:

| File | Description |
|------|-------------|
| `gesture_clf.joblib` | Trained MLP classifier |
| `scaler.joblib` | MinMaxScaler fitted on training data |
| `label_encoder.joblib` | Maps class indices to gesture names |
| `feature_dim.npy` | Feature vector size (144 or 147) |
| `confusion_matrix.png` | Evaluation plot |

### 6. Run live inference

```bash
python live_inference.py
```

Options:

```bash
python live_inference.py --confidence 0.75 --smooth 12
```

| Flag | Default | Description |
|------|---------|-------------|
| `--confidence` | `0.65` | Minimum probability to display a gesture |
| `--smooth` | `10` | Frames to average for temporal smoothing |

Press `Q` in the window to quit.

## Project Structure

```
.
├── collect_data.py      # Record gesture samples from webcam
├── train.py             # Train MLP classifier on collected data
├── live_inference.py    # Real-time gesture recognition
├── test_mediapipe.py    # 5-second MediaPipe detection test
├── test_frame.py        # Save webcam snapshot for debugging
├── find_camera.py       # Scan camera indices 0–6
├── diagnose.py          # Inspect .npy training data quality
├── requirements.txt     # Python dependencies
├── data/
│   └── raw/             # Collected .npy files (gitignored)
└── models/              # Trained model artifacts (gitignored)
```

## Scripts Reference

| Script | Purpose |
|--------|---------|
| `find_camera.py` | Scans indices 0–6, saves `cam_<index>.jpg` snapshots |
| `test_frame.py` | Tests indices 0, 1, 2; saves `frame_test_<index>.jpg` |
| `test_mediapipe.py` | Runs Holistic for 5 s, prints detection rates |
| `collect_data.py` | Interactive data collection with live landmark overlay |
| `diagnose.py` | Statistical report on collected `.npy` files |
| `train.py` | Trains MLP, prints CV score and confusion matrix |
| `live_inference.py` | Real-time classification with HUD overlay |

## Troubleshooting

### Webcam not opening

1. Run `python find_camera.py` and check which `cam_<index>.jpg` shows your face.
2. Update `VideoCapture(<index>)` in the scripts listed above.
3. On Windows, `find_camera.py` uses `cv2.CAP_DSHOW` for better compatibility.

### MediaPipe detects nothing

- Improve lighting — face the camera toward a window or lamp.
- Confirm the correct camera index.
- Run `python test_mediapipe.py` and check the detection percentages.
- Reinstall MediaPipe: `pip install --force-reinstall mediapipe`

### Black or corrupted frames

- Some cameras need a warm-up period; scripts already read ~30 frames before capturing.
- Run `python test_frame.py` and inspect `frame_test_<index>.jpg`.

### Poor training accuracy

1. Run `python diagnose.py` — look for constant columns or low inter-class distance.
2. Collect more samples per class (200+ recommended, 300+ for `idle`).
3. Ensure gestures are visually distinct and consistently performed.
4. For head gestures, keep hands out of frame so face features dominate.
5. Delete `data/raw/*.npy` and re-collect if you upgraded from v1 (144 features) with bad data.

### Model always predicts one class

Usually caused by imbalanced data, all-zero features, or missing detection flags. Re-collect with `collect_data.py` (v2) and verify with `diagnose.py` before retraining.

## Tech Stack

| Library | Role |
|---------|------|
| [MediaPipe](https://github.com/google/mediapipe) | Holistic landmark detection (hands + face) |
| [OpenCV](https://opencv.org/) | Webcam capture and display |
| [scikit-learn](https://scikit-learn.org/) | MLP classifier, scaling, evaluation |
| [NumPy](https://numpy.org/) | Feature vector storage |
| [Matplotlib](https://matplotlib.org/) | Confusion matrix plot |

## License

Add a license before publishing. [MIT](https://choosealicense.com/licenses/mit/) is a common choice for ML hobby projects.

## Acknowledgments

Built with [MediaPipe Holistic](https://developers.google.com/mediapipe/solutions/vision/holistic_landmarker) for real-time pose, hand, and face landmark tracking.
