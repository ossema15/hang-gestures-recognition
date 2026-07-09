"""
train.py  (v2 — fixes collapsed model)
---------------------------------------
Key changes vs v1:
  - Features now include detection flags (3 extra values)
  - MinMaxScaler instead of StandardScaler (handles zero-heavy vectors better)
  - Better MLP hyperparameters: lower lr, higher alpha, lbfgs option
  - Stratified k-fold cross-validation score printed for confidence

Usage:
    python train.py
    python train.py --hidden 256 128 64 --epochs 1000
"""

import os
import argparse
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline

DATA_DIR  = "data/raw"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURE_DIM_V1 = 144
FEATURE_DIM_V2 = 147  # +3 detection flags


def load_dataset(data_dir: str):
    X, y = [], []
    files = [f for f in os.listdir(data_dir) if f.endswith(".npy")]
    if not files:
        raise FileNotFoundError(f"No .npy files in '{data_dir}'. Run collect_data.py first.")

    print(f"\n[INFO] Loading {len(files)} gesture class(es):")
    for fname in sorted(files):
        label = os.path.splitext(fname)[0]
        arr   = np.load(os.path.join(data_dir, fname))

        # ── Upgrade v1 features (144) to v2 (147) if needed ──────────────────
        if arr.shape[1] == FEATURE_DIM_V1:
            print(f"  [UPGRADE] {fname}: adding detection flags from existing data")
            # Infer flags from whether the zero-blocks are all-zero
            left_flag  = (arr[:, 0:63]  != 0).any(axis=1).astype(np.float32).reshape(-1,1)
            right_flag = (arr[:, 63:126] != 0).any(axis=1).astype(np.float32).reshape(-1,1)
            face_flag  = (arr[:, 126:]  != 0).any(axis=1).astype(np.float32).reshape(-1,1)
            arr = np.hstack([arr, left_flag, right_flag, face_flag])

        X.append(arr)
        y.extend([label] * len(arr))
        print(f"  {label:30s} → {len(arr)} samples")

    return np.vstack(X), np.array(y)


def train(hidden_layers=(256, 128, 64), max_iter=1000):
    X, y_raw = load_dataset(DATA_DIR)

    le = LabelEncoder()
    y  = le.fit_transform(y_raw)

    # MinMaxScaler: maps everything to [0,1], handles sparse/zero vectors safely
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n[INFO] Train: {len(X_train)}  |  Test: {len(X_test)}")
    print(f"[INFO] Classes: {list(le.classes_)}")

    clf = MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        learning_rate_init=0.0005,   # lower lr = more stable
        alpha=0.001,                  # L2 regularization
        batch_size=32,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=42,
        verbose=True,
    )

    print(f"\n[INFO] Training MLP {hidden_layers} …")
    clf.fit(X_train, y_train)

    # Cross-val on full scaled data
    cv_scores = cross_val_score(clf, X_scaled, y, cv=StratifiedKFold(5), scoring="accuracy")
    print(f"\n[INFO] 5-fold CV accuracy: {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")

    y_pred = clf.predict(X_test)
    print("\n── Classification Report ──────────────────────────────────────")
    print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=le.classes_,
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("Confusion Matrix — Gesture Classifier v2")
    plt.tight_layout()
    cm_path = os.path.join(MODEL_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    print(f"[SAVED] {cm_path}")

    joblib.dump(clf,    os.path.join(MODEL_DIR, "gesture_clf.joblib"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
    joblib.dump(le,     os.path.join(MODEL_DIR, "label_encoder.joblib"))

    # Save feature dim so live_inference knows which version
    np.save(os.path.join(MODEL_DIR, "feature_dim.npy"), np.array([X.shape[1]]))

    print(f"[SAVED] models/  (feature_dim={X.shape[1]})")
    accuracy = (y_pred == y_test).mean()
    print(f"\n✓ Test accuracy: {accuracy*100:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", nargs="+", type=int, default=[256, 128, 64])
    parser.add_argument("--epochs", type=int, default=1000)
    args = parser.parse_args()
    train(hidden_layers=tuple(args.hidden), max_iter=args.epochs)