"""
PAMAP2 preprocessing (Milestone 2) - B351/Q351 Final Project
Loads PAMAP2 with Pandas/NumPy, handles missing values, removes irrelevant
measurements, extracts features + labels, and builds train/test sets.
Output: pamap2_prepped.npz, pamap2_features.csv
"""
import argparse, glob, os
import numpy as np
import pandas as pd

ACTIVITIES = {
    1: "lying", 2: "sitting", 3: "standing", 4: "walking", 5: "running",
    6: "cycling", 7: "nordic_walking", 9: "watching_TV", 10: "computer_work",
    11: "car_driving", 12: "ascending_stairs", 13: "descending_stairs",
    16: "vacuum_cleaning", 17: "ironing", 18: "folding_laundry",
    19: "house_cleaning", 20: "playing_soccer", 24: "rope_jumping",
}
IMU_FIELDS = (["temp"] + [f"acc16_{a}" for a in "xyz"] + [f"acc6_{a}" for a in "xyz"]
              + [f"gyro_{a}" for a in "xyz"] + [f"mag_{a}" for a in "xyz"]
              + [f"orient_{i}" for i in range(4)])
COLUMNS = ["timestamp", "activity_id", "heart_rate"] + [
    f"{loc}_{f}" for loc in ("hand", "chest", "ankle") for f in IMU_FIELDS]

p = argparse.ArgumentParser()
p.add_argument("--data-dir", default="PAMAP2_Dataset")
p.add_argument("--window", type=int, default=256)
p.add_argument("--test-size", type=float, default=0.2)
p.add_argument("--split", choices=["random", "subject"], default="random")
p.add_argument("--test-subjects", nargs="*", type=int, default=[105, 106])
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

# 1. LOAD
files = sorted(glob.glob(os.path.join(args.data_dir, "Protocol", "subject*.dat")))
if not files:
    raise SystemExit(f"No subject*.dat files found in {args.data_dir}/Protocol")
frames = []
for f in files:
    d = pd.read_csv(f, sep=r"\s+", header=None, names=COLUMNS)
    d["subject"] = int(os.path.basename(f)[7:10])
    frames.append(d)
    print(f"  loaded {os.path.basename(f)}: {len(d):,} rows")
df = pd.concat(frames, ignore_index=True)
print(f"Raw data: {df.shape[0]:,} rows x {df.shape[1]} columns")

# 2. REMOVE IRRELEVANT MEASUREMENTS
# activity 0 = transient (README says discard); orientation = invalid; acc6 saturates
before = len(df)
df = df[df["activity_id"] != 0]
print(f"Removed {before - len(df):,} transient rows (activity 0)")
drop_cols = [c for c in df.columns if "orient" in c or "acc6" in c]
df = df.drop(columns=drop_cols)
print(f"Removed {len(drop_cols)} irrelevant columns (orientation + acc6)")

# 3. HANDLE MISSING VALUES
print("Missing values before cleaning:")
print(df.isna().sum()[df.isna().sum() > 0].to_string())
df = df.sort_values(["subject", "timestamp"])
df["heart_rate"] = df.groupby("subject")["heart_rate"].transform(
    lambda s: s.interpolate(limit_direction="both"))
sensor_cols = [c for c in df.columns if c not in ("timestamp", "activity_id", "subject")]
df[sensor_cols] = df.groupby("subject")[sensor_cols].transform(
    lambda s: s.interpolate(limit=10, limit_direction="both"))
before = len(df)
df = df.dropna()
print(f"Dropped {before - len(df):,} rows with long sensor dropouts. NaNs left: {df.isna().sum().sum()}")

# 4. EXTRACT FEATURES + LABELS (2.56 s windows -> mean/std/min/max per sensor)
seg_id = ((df["activity_id"] != df["activity_id"].shift())
          | (df["subject"] != df["subject"].shift())
          | (df["timestamp"].diff() > 1.0)).cumsum()
df["window"] = df.groupby(seg_id).cumcount() // args.window
df["segment"] = seg_id
g = df.groupby(["segment", "window"])
feats = g[sensor_cols].agg(["mean", "std", "min", "max"])
feats.columns = [f"{c}_{stat}" for c, stat in feats.columns]
meta = g.agg(activity_id=("activity_id", "first"), subject=("subject", "first"), n=("timestamp", "size"))
table = pd.concat([meta, feats], axis=1)
table = table[table["n"] == args.window].drop(columns="n").reset_index(drop=True)
table["activity"] = table["activity_id"].map(ACTIVITIES)
table.to_csv("pamap2_features.csv", index=False)

feature_names = [c for c in table.columns if c not in ("activity_id", "subject", "activity")]
X = table[feature_names].to_numpy(dtype=np.float64)
activity_ids, y = np.unique(table["activity_id"].to_numpy(), return_inverse=True)
activity_names = np.array([ACTIVITIES[a] for a in activity_ids])
subjects = table["subject"].to_numpy()
print(f"\nFeature table: {X.shape[0]:,} windows x {X.shape[1]} features")
print("Windows per activity:")
print(table["activity"].value_counts().to_string())

# 5. TRAIN / TEST SPLIT
rng = np.random.default_rng(args.seed)
if args.split == "subject":
    test_mask = np.isin(subjects, args.test_subjects)
    train_idx, test_idx = np.where(~test_mask)[0], np.where(test_mask)[0]
else:
    train_idx, test_idx = [], []
    for k in np.unique(y):
        idx = rng.permutation(np.where(y == k)[0])
        n_test = max(1, int(round(len(idx) * args.test_size)))
        test_idx.extend(idx[:n_test]); train_idx.extend(idx[n_test:])
    train_idx, test_idx = rng.permutation(train_idx), rng.permutation(test_idx)
X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
mu, sd = X_train.mean(axis=0), X_train.std(axis=0)
sd[sd == 0] = 1
X_train, X_test = (X_train - mu) / sd, (X_test - mu) / sd

np.savez("pamap2_prepped.npz", X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
         feature_names=np.array(feature_names), activity_names=activity_names,
         train_subjects=subjects[train_idx], test_subjects=subjects[test_idx])
print(f"\nSplit: {args.split} | Train: {X_train.shape} | Test: {X_test.shape}")
print(f"NaNs in final data: {np.isnan(X_train).sum() + np.isnan(X_test).sum()}")
print("Saved -> pamap2_prepped.npz and pamap2_features.csv")
