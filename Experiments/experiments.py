"""
Milestone 5: Parameter & Feature Experiments - B351/Q351 Final Project

Runs 4 experiments with the same KNN and Decision Tree we built in Milestones 3 and 4:
  1. KNN: different k values
  2. Decision Tree: different max_depth and min_samples_split (train vs validation accuracy)
  3. Sensors: which groups of measurements matter (hand / chest / ankle / heart rate / ...)
  4. Training size: 10%, 25%, 50%, 75%, 100% of the training data

Fair-testing rule: settings are CHOSEN on a validation set (20% carved out of the training
data). The test set is only used to report results, never to pick settings.

Run:    python Experiments/experiments.py
Output: Experiments/results/*.csv, *.png and best_settings.txt
"""
import csv
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))  # folder this script is in
DATA = os.path.join(HERE, "..", "PAMAP2 Data", "pamap2_prepped.npz")
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
SEED = 42

# LOAD THE PREPPED DATA (same file as knn.py and decision_tree.py)
d = np.load(DATA, allow_pickle=True)
X_train_full, X_test = d["X_train"], d["X_test"]
y_train_full, y_test = d["y_train"], d["y_test"]
activity_names = d["activity_names"]
feature_names = np.array([str(f) for f in d["feature_names"]])
n_classes = len(activity_names)


def stratified_pick(y, fraction, rng):
    """Pick `fraction` of the rows from each activity, so every activity keeps its share."""
    picked = []
    for k in np.unique(y):
        idx = rng.permutation(np.where(y == k)[0])
        picked.extend(idx[:max(1, int(round(len(idx) * fraction)))])
    return np.array(sorted(picked))


# VALIDATION SET: 20% of the training data, used only to choose settings
rng = np.random.default_rng(SEED)
val_idx = stratified_pick(y_train_full, 0.2, rng)
fit_idx = np.setdiff1d(np.arange(len(y_train_full)), val_idx)
X_fit, y_fit = X_train_full[fit_idx], y_train_full[fit_idx]
X_val, y_val = X_train_full[val_idx], y_train_full[val_idx]
print(f"Fit: {len(y_fit)} | Validation: {len(y_val)} | Test: {len(y_test)} | Features: {X_fit.shape[1]}")


# ================= THE TWO MODELS (same code as Milestones 3 and 4) =================
class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train, self.y_train = X, y
        return self

    def neighbor_order(self, X, batch=500):
        """Training rows sorted from closest to farthest, for every test row."""
        orders = []
        for s in range(0, len(X), batch):
            A = X[s:s + batch]
            sq = (A ** 2).sum(1)[:, None] + (self.X_train ** 2).sum(1)[None, :] - 2 * A @ self.X_train.T
            orders.append(np.argsort(np.sqrt(np.maximum(sq, 0)), axis=1, kind="stable")[:, :64])
        return np.vstack(orders)

    def predict(self, X, order=None):
        order = self.neighbor_order(X) if order is None else order
        return np.array([self._vote(labels) for labels in self.y_train[order[:, :self.k]]])

    @staticmethod
    def _vote(labels):
        while True:  # on a tie, drop the farthest neighbor and vote again
            counts = np.bincount(labels)
            winners = np.flatnonzero(counts == counts.max())
            if len(winners) == 1:
                return winners[0]
            labels = labels[:-1]


class DecisionTree:
    def __init__(self, max_depth=10, min_samples_split=5):
        self.max_depth = max_depth if max_depth is not None else 10 ** 9
        self.min_samples_split = min_samples_split

    def fit(self, X, y, n_classes):
        self.n_classes = n_classes
        self.tree = self.grow(X, y, 0)
        return self

    @staticmethod
    def entropy(p):
        return -np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0).sum(axis=1)

    def best_split(self, X, y):
        n, n_features = X.shape
        onehot = np.eye(self.n_classes)[y]
        total = onehot.sum(axis=0)
        n_left = np.arange(1, n)[:, None]
        n_right = n - n_left
        best_feature, best_threshold, best_entropy = None, None, np.inf
        for feature in range(n_features):
            order = np.argsort(X[:, feature])
            xs = X[order, feature]
            left = np.cumsum(onehot[order], axis=0)[:-1]
            right = total - left
            entropy = (n_left[:, 0] / n) * self.entropy(left / n_left) + (n_right[:, 0] / n) * self.entropy(right / n_right)
            entropy[xs[:-1] == xs[1:]] = np.inf
            i = entropy.argmin()
            if entropy[i] < best_entropy:
                best_entropy, best_feature, best_threshold = entropy[i], feature, (xs[i] + xs[i + 1]) / 2
        return best_feature, best_threshold, best_entropy

    def grow(self, X, y, depth):
        majority = np.bincount(y, minlength=self.n_classes).argmax()
        if depth >= self.max_depth or len(y) < self.min_samples_split or len(np.unique(y)) == 1:
            return majority
        feature, threshold, _ = self.best_split(X, y)
        if feature is None:
            return majority
        go_left = X[:, feature] <= threshold
        return {"feature": feature, "threshold": threshold,
                "left": self.grow(X[go_left], y[go_left], depth + 1),
                "right": self.grow(X[~go_left], y[~go_left], depth + 1)}

    def _predict(self, x):
        node = self.tree
        while isinstance(node, dict):
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node

    def predict(self, X):
        return np.array([self._predict(x) for x in X])

    def depth(self, node="root"):
        node = self.tree if node == "root" else node
        return 0 if not isinstance(node, dict) else 1 + max(self.depth(node["left"]), self.depth(node["right"]))


def scores(y_true, y_pred):
    """Accuracy and macro precision / recall / F1 (same math as knn.py and decision_tree.py)."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    return {"accuracy": tp.sum() / cm.sum(), "precision": precision.mean(), "recall": recall.mean(), "f1": f1.mean()}


def save_csv(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"  saved results/{name}")


# ================= EXPERIMENT 1: K VALUES =================
print("\nExperiment 1: KNN k values (chosen on validation)")
K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21]
knn = KNN().fit(X_fit, y_fit)
val_order = knn.neighbor_order(X_val)  # distances only depend on the data, so compute them once for every k
k_rows = []
for k in K_VALUES:
    knn.k = k
    s = scores(y_val, knn.predict(X_val, val_order))
    k_rows.append({"k": k, "val_accuracy": s["accuracy"], "val_precision": s["precision"],
                   "val_recall": s["recall"], "val_f1": s["f1"]})
    print(f"  k = {k:>2}: validation accuracy {s['accuracy']:.4f}, F1 {s['f1']:.4f}")
save_csv("k_values.csv", k_rows)
best_k = max(k_rows, key=lambda r: (r["val_f1"], -r["k"]))["k"]  # best F1; on a tie, the smaller k
print(f"  best k = {best_k}")

# ================= EXPERIMENT 2: TREE SETTINGS =================
print("\nExperiment 2: Decision Tree settings (chosen on validation)")
DEPTHS = [3, 5, 8, 10, 15, 20, None]
SPLITS = [2, 5, 10, 20, 50]
tree_rows = []
for depth in DEPTHS:
    for split in SPLITS:
        t0 = time.time()
        tree = DecisionTree(depth, split).fit(X_fit, y_fit, n_classes)
        train_time = time.time() - t0
        tr = scores(y_fit, tree.predict(X_fit))
        va = scores(y_val, tree.predict(X_val))
        tree_rows.append({"max_depth": "none" if depth is None else depth, "min_samples_split": split,
                          "actual_depth": tree.depth(), "train_accuracy": tr["accuracy"],
                          "val_accuracy": va["accuracy"], "val_f1": va["f1"],
                          "gap_train_minus_val": tr["accuracy"] - va["accuracy"], "train_seconds": train_time})
        print(f"  depth {str(depth):>4}, min split {split:>2}: train {tr['accuracy']:.4f} | validation {va['accuracy']:.4f}"
              f" | real depth {tree.depth()}")
save_csv("tree_configs.csv", tree_rows)
best_tree = max(tree_rows, key=lambda r: (r["val_f1"], -r["actual_depth"]))
best_depth = None if best_tree["max_depth"] == "none" else best_tree["max_depth"]
best_split = best_tree["min_samples_split"]
print(f"  best tree: max depth = {best_tree['max_depth']}, min samples split = {best_split}")


def run_both(X_tr, y_tr, X_te, y_te):
    """Train both models with the best settings and score them."""
    knn = KNN(best_k).fit(X_tr, y_tr)
    tree = DecisionTree(best_depth, best_split).fit(X_tr, y_tr, n_classes)
    return scores(y_te, knn.predict(X_te)), scores(y_te, tree.predict(X_te))


# ================= FINAL CHECK: BEST SETTINGS ON THE TEST SET =================
print("\nBest settings, trained on all 5,050 training windows, scored on the test set")
knn_test, tree_test = run_both(X_train_full, y_train_full, X_test, y_test)
final_rows = [{"model": f"KNN (k = {best_k})", **{f"test_{m}": v for m, v in knn_test.items()}},
              {"model": f"Decision Tree (max depth = {best_tree['max_depth']}, min split = {best_split})",
               **{f"test_{m}": v for m, v in tree_test.items()}}]
for r in final_rows:
    print(f"  {r['model']}: accuracy {r['test_accuracy']:.4f}, F1 {r['test_f1']:.4f}")
save_csv("best_settings_test.csv", final_rows)

# ================= EXPERIMENT 3: WHICH MEASUREMENTS MATTER =================
print("\nExperiment 3: sensor and measurement groups (best settings, test set)")
has = lambda *parts: np.array([any(p in f for p in parts) for f in feature_names])
GROUPS = [
    ("All 124 features", np.ones(len(feature_names), bool)),
    ("Hand sensor only", has("hand_")),
    ("Chest sensor only", has("chest_")),
    ("Ankle sensor only", has("ankle_")),
    ("Heart rate only", has("heart_rate")),
    ("Accelerometers only", has("_acc16_")),
    ("Gyroscopes only", has("_gyro_")),
    ("Magnetometers only", has("_mag_")),
    ("Temperature only", has("_temp_")),
    ("Everything except heart rate", ~has("heart_rate")),
    ("Averages only (mean)", has("_mean")),
    ("Average + spread (mean, std)", has("_mean", "_std")),
]
group_rows = []
for name, mask in GROUPS:
    k_s, t_s = run_both(X_train_full[:, mask], y_train_full, X_test[:, mask], y_test)
    group_rows.append({"group": name, "n_features": int(mask.sum()),
                       "knn_accuracy": k_s["accuracy"], "knn_f1": k_s["f1"],
                       "tree_accuracy": t_s["accuracy"], "tree_f1": t_s["f1"]})
    print(f"  {name:<30} ({mask.sum():>3} features): KNN {k_s['accuracy']:.4f} | Tree {t_s['accuracy']:.4f}")
save_csv("feature_groups.csv", group_rows)

# ================= EXPERIMENT 4: TRAINING SIZE =================
print("\nExperiment 4: training-set size (best settings, same test set every time)")
FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]
REPEATS = 5  # smaller sizes are random picks, so average 5 different picks
size_rows = []
for frac in FRACTIONS:
    for rep in range(REPEATS if frac < 1 else 1):
        idx = stratified_pick(y_train_full, frac, np.random.default_rng(SEED + rep))
        k_s, t_s = run_both(X_train_full[idx], y_train_full[idx], X_test, y_test)
        size_rows.append({"fraction": frac, "n_train": len(idx), "repeat": rep + 1,
                          "knn_accuracy": k_s["accuracy"], "knn_f1": k_s["f1"],
                          "tree_accuracy": t_s["accuracy"], "tree_f1": t_s["f1"]})
    part = [r for r in size_rows if r["fraction"] == frac]
    print(f"  {int(frac * 100):>3}% ({part[0]['n_train']:>4} windows): KNN {np.mean([r['knn_accuracy'] for r in part]):.4f}"
          f" | Tree {np.mean([r['tree_accuracy'] for r in part]):.4f}")
save_csv("training_size.csv", size_rows)

with open(os.path.join(OUT, "best_settings.txt"), "w") as f:
    f.write(f"Best k (by validation F1): {best_k}\n")
    f.write(f"Best tree (by validation F1): max_depth = {best_tree['max_depth']}, min_samples_split = {best_split}\n")
    for r in final_rows:
        f.write(f"{r['model']}: test accuracy {r['test_accuracy']:.4f}, test macro F1 {r['test_f1']:.4f}\n")

# ================= CHARTS =================
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("\nInstall matplotlib to also save the charts")
    raise SystemExit

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11})


def finish(fig, ax, title, subtitle, name):
    ax.set_title(title, loc="left", fontsize=14, color=INK, pad=24, fontweight="bold")
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)
    print(f"  saved results/{name}")


print("\nCharts")
# 1) accuracy vs k
fig, ax = plt.subplots(figsize=(9, 5))
ks = [r["k"] for r in k_rows]
acc = [r["val_accuracy"] * 100 for r in k_rows]
ax.plot(ks, acc, color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.5)
for k, a in zip(ks, acc):
    ax.annotate(f"{a:.1f}", (k, a), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9, color=INK)
ax.set_xticks(ks)
ax.set_xlabel("k (number of neighbors)")
ax.set_ylabel("Validation accuracy (%)")
finish(fig, ax, "KNN: accuracy for each k", f"Chosen on the validation set. Best k = {best_k}.", "k_values.png")

# 2) train vs validation accuracy as the tree gets deeper (at the best min split)
fig, ax = plt.subplots(figsize=(9, 5))
rows = [r for r in tree_rows if r["min_samples_split"] == best_split]
labels = [str(r["max_depth"]) for r in rows]
x = np.arange(len(rows))
for key, color, name in (("train_accuracy", ORANGE, "Training data"), ("val_accuracy", BLUE, "Validation data")):
    y = [r[key] * 100 for r in rows]
    ax.plot(x, y, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=name)
    ax.annotate(name, (x[-1], y[-1]), textcoords="offset points", xytext=(8, 0), va="center", fontsize=10, color=INK)
ax.set_xticks(x, labels)
ax.set_xlim(-0.3, len(rows) - 0.3 + 1.4)
ax.set_xlabel("Max depth (how many questions deep)")
ax.set_ylabel("Accuracy (%)")
ax.legend(loc="lower right", frameon=False)
finish(fig, ax, "Decision Tree: deeper trees start to memorize",
       f"Min samples split = {best_split}. The gap between the lines is overfitting.", "tree_depth.png")

# 3) tree settings grid (validation accuracy)
grid = np.array([[next(r["val_accuracy"] for r in tree_rows if r["max_depth"] == ("none" if dp is None else dp)
                       and r["min_samples_split"] == sp) * 100 for sp in SPLITS] for dp in DEPTHS])
fig, ax = plt.subplots(figsize=(8, 6))
ax.grid(False)
im = ax.imshow(grid, cmap="Blues", aspect="auto")
for i in range(len(DEPTHS)):
    for j in range(len(SPLITS)):
        ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=10,
                color="white" if grid[i, j] > grid.min() + 0.6 * (grid.max() - grid.min()) else INK)
ax.set_xticks(range(len(SPLITS)), SPLITS)
ax.set_yticks(range(len(DEPTHS)), ["no limit" if dp is None else dp for dp in DEPTHS])
ax.set_xlabel("Min samples split")
ax.set_ylabel("Max depth")
fig.colorbar(im, ax=ax, label="Validation accuracy (%)")
finish(fig, ax, "Decision Tree: validation accuracy for every setting",
       f"Best: max depth {best_tree['max_depth']}, min split {best_split}", "tree_settings_grid.png")

# 4) which measurements matter
fig, ax = plt.subplots(figsize=(10, 7))
order = sorted(group_rows, key=lambda r: r["knn_accuracy"])
y = np.arange(len(order))
h = 0.38
ax.barh(y + h / 2, [r["knn_accuracy"] * 100 for r in order], height=h - 0.04, color=BLUE, label=f"KNN (k = {best_k})")
ax.barh(y - h / 2, [r["tree_accuracy"] * 100 for r in order], height=h - 0.04, color=ORANGE, label="Decision Tree")
for i, r in enumerate(order):
    ax.text(r["knn_accuracy"] * 100 + 0.8, i + h / 2, f"{r['knn_accuracy'] * 100:.1f}", va="center", fontsize=8, color=INK)
    ax.text(r["tree_accuracy"] * 100 + 0.8, i - h / 2, f"{r['tree_accuracy'] * 100:.1f}", va="center", fontsize=8, color=INK)
ax.set_yticks(y, [f"{r['group']} ({r['n_features']})" for r in order])
ax.set_xlim(0, 105)
ax.set_xlabel("Test accuracy (%)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", frameon=False)
finish(fig, ax, "Which measurements matter?", "Each model trained using only that group of features (count in brackets)",
       "feature_groups.png")

# 5) training size
fig, ax = plt.subplots(figsize=(9, 5))
for key, color, name in (("knn_accuracy", BLUE, f"KNN (k = {best_k})"), ("tree_accuracy", ORANGE, "Decision Tree")):
    n = [np.mean([r["n_train"] for r in size_rows if r["fraction"] == f]) for f in FRACTIONS]
    m = [np.mean([r[key] for r in size_rows if r["fraction"] == f]) * 100 for f in FRACTIONS]
    s = [np.std([r[key] for r in size_rows if r["fraction"] == f]) * 100 for f in FRACTIONS]
    ax.errorbar(n, m, yerr=s, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, capsize=4, label=name)
    ax.annotate(name, (n[-1], m[-1]), textcoords="offset points", xytext=(10, 0), va="center", fontsize=10, color=INK)
ax.set_xticks([round(v) for v in n], [f"{int(f * 100)}%\n{round(v)}" for f, v in zip(FRACTIONS, n)])
ax.set_xlim(0, n[-1] * 1.3)
ax.set_xlabel("Share of the training data used (number of windows)")
ax.set_ylabel("Test accuracy (%)")
ax.legend(loc="lower right", frameon=False)
finish(fig, ax, "More training data helps, but less and less",
       "Same 2,491 test windows every time. Dots are the average of 5 random picks; bars show the spread.",
       "training_size.png")
print("\nDone. Everything is in Experiments/results/")
