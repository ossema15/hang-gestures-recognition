"""
diagnose.py
-----------
Inspects your .npy files and prints stats to identify why training fails.
Run: python diagnose.py
"""
import numpy as np
import os

DATA_DIR = "data/raw"

files = [f for f in os.listdir(DATA_DIR) if f.endswith(".npy")]
print(f"{'='*60}")
print(f"DIAGNOSIS REPORT")
print(f"{'='*60}\n")

all_X = []
all_y = []

for fname in sorted(files):
    label = os.path.splitext(fname)[0]
    arr   = np.load(os.path.join(DATA_DIR, fname))
    all_X.append(arr)
    all_y.extend([label]*len(arr))

    print(f"[{label}]  shape={arr.shape}  dtype={arr.dtype}")
    print(f"  min={arr.min():.4f}  max={arr.max():.4f}  mean={arr.mean():.4f}")

    # How many features are all-zero across ALL samples?
    zero_cols = (arr == 0).all(axis=0).sum()
    print(f"  Features that are 0.0 in EVERY sample: {zero_cols}/{arr.shape[1]}")

    # Per-sample: how many features are zero?
    zeros_per_sample = (arr == 0).sum(axis=1)
    print(f"  Zeros per sample: min={zeros_per_sample.min()}  "
          f"max={zeros_per_sample.max()}  "
          f"mean={zeros_per_sample.mean():.1f}")

    # Last 3 features = detection flags (if v2)
    if arr.shape[1] == 147:
        lf = arr[:, 144]
        rf = arr[:, 145]
        ff = arr[:, 146]
        print(f"  Detection flags (left/right/face): "
              f"L={lf.mean():.2f}  R={rf.mean():.2f}  F={ff.mean():.2f}")
    print()

X = np.vstack(all_X)
print(f"{'='*60}")
print(f"COMBINED  shape={X.shape}")

# Find constant columns (variance=0) — these kill gradient
variances = X.var(axis=0)
const_cols = (variances < 1e-8).sum()
print(f"Constant columns (var < 1e-8): {const_cols}/{X.shape[1]}")
print(f"  → These become NaN after StandardScaler / cause issues with MinMaxScaler")

# Feature range
print(f"\nFeature value ranges:")
print(f"  Global min : {X.min():.6f}")
print(f"  Global max : {X.max():.6f}")
print(f"  Non-zero % : {(X != 0).mean()*100:.1f}%")

# Check if classes are separable at all (mean distance between classes)
print(f"\nClass mean vectors (first 10 features):")
labels = np.array(all_y)
for lbl in sorted(set(all_y)):
    mask = labels == lbl
    print(f"  {lbl:12s}: {X[mask,:10].mean(axis=0).round(3)}")

print(f"\n{'='*60}")
print("VERDICT:")
if const_cols > 10:
    print(f"  ✗ {const_cols} constant columns — MinMaxScaler will produce NaN/inf")
    print("    FIX: delete .npy files and re-collect with new collect_data.py")
else:
    print(f"  ✓ No major constant column issue")
    means = []
    for lbl in sorted(set(all_y)):
        mask = labels == lbl
        means.append(X[mask].mean(axis=0))
    dists = []
    for i in range(len(means)):
        for j in range(i+1, len(means)):
            dists.append(np.linalg.norm(means[i]-means[j]))
    print(f"  Mean inter-class distance: {np.mean(dists):.4f}")
    if np.mean(dists) < 0.05:
        print("  ✗ Classes are very close in feature space — data quality issue")
    else:
        print("  ✓ Classes appear separable")
