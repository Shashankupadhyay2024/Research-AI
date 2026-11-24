"""
Milestone 3: KNN Implementation - B351/Q351 Final Project
K-Nearest Neighbors classifier written from scratch with NumPy, trained on the
prepped PAMAP2 data, evaluated with accuracy, precision, and recall.

Run:    python knn.py            (default k = 5)
        python knn.py --k 7
Output: knn_results.txt, knn_confusion_matrix.png
"""
import argparse
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--k", type=int, default=5, help="number of neighbors")
p.add_argument("--data", default="pamap2_prepped.npz")
args = p.parse_args()


# ================= 1. LOAD THE PREPPED DATA =================
d = np.load(args.data, allow_pickle=True)
X_train, X_test = d["X_train"], d["X_test"]
y_train, y_test = d["y_train"], d["y_test"]
activity_names = d["activity_names"]
n_classes = len(activity_names)
print(f"Train: {X_train.shape} | Test: {X_test.shape} | Classes: {n_classes} | k = {args.k}")


# ================= 2. THE KNN CLASSIFIER =================
class KNN:
    """
    KNN has no real "training": it memorizes the training data.
    To predict a new sample it:
      1. measures the distance from the sample to every training sample
      2. picks the k closest ones (the "nearest neighbors")
      3. takes a majority vote of their labels
    """

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        return self

    def _distances(self, X):
        # Euclidean distance between every test row and every train row, all at once:
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        sq = (X ** 2).sum(axis=1)[:, None] + (self.X_train ** 2).sum(axis=1)[None, :] \
             - 2 * X @ self.X_train.T
        return np.sqrt(np.maximum(sq, 0))

    def predict(self, X, batch=500):
        preds = []
        for start in range(0, len(X), batch):  # in batches to keep memory low
            dist = self._distances(X[start:start + batch])
            nearest = np.argsort(dist, axis=1)[:, :self.k]      # indices of k closest
            neighbor_labels = self.y_train[nearest]              # their labels
            for labels in neighbor_labels:
                preds.append(self._vote(labels))
        return np.array(preds)

    @staticmethod
    def _vote(labels):
        # labels are sorted closest-first. On a tie, drop the farthest neighbor and re-vote.
        while True:
            counts = np.bincount(labels)
            winners = np.flatnonzero(counts == counts.max())
            if len(winners) == 1:
                return winners[0]
            labels = labels[:-1]


# ================= 3. EVALUATION METRICS =================
def confusion_matrix(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)            # rows = true activity, cols = predicted
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def metrics(cm):
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros_like(tp), where=cm.sum(axis=0) > 0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros_like(tp), where=cm.sum(axis=1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    accuracy = tp.sum() / cm.sum()
    return accuracy, precision, recall, f1


# ================= 4. TRAIN + PREDICT =================
knn = KNN(k=args.k).fit(X_train, y_train)
t0 = time.time()
y_pred = knn.predict(X_test)
pred_time = time.time() - t0

cm = confusion_matrix(y_test, y_pred, n_classes)
accuracy, precision, recall, f1 = metrics(cm)

# ================= 5. REPORT =================
lines = [
    f"KNN results (k = {args.k}, Euclidean distance, majority vote)",
    f"Train samples: {len(X_train)} | Test samples: {len(X_test)} | Prediction time: {pred_time:.2f}s",
    "",
    f"Accuracy:          {accuracy:.4f}",
    f"Macro precision:   {precision.mean():.4f}",
    f"Macro recall:      {recall.mean():.4f}",
    f"Macro F1:          {f1.mean():.4f}",
    "",
    f"{'Activity':<20}{'Precision':>10}{'Recall':>10}{'F1':>10}{'Support':>10}",
]
for i, name in enumerate(activity_names):
    lines.append(f"{name:<20}{precision[i]:>10.3f}{recall[i]:>10.3f}{f1[i]:>10.3f}{cm[i].sum():>10}")

# most common mistakes
off = cm.copy()
np.fill_diagonal(off, 0)
lines += ["", "Most common mistakes (true -> predicted: count):"]
for idx in np.argsort(off, axis=None)[::-1][:5]:
    t, pr = np.unravel_index(idx, off.shape)
    if off[t, pr] > 0:
        lines.append(f"  {activity_names[t]} -> {activity_names[pr]}: {off[t, pr]}")

# sanity check against scikit-learn's KNN (if installed)
try:
    from sklearn.neighbors import KNeighborsClassifier
    sk_pred = KNeighborsClassifier(n_neighbors=args.k).fit(X_train, y_train).predict(X_test)
    lines += ["", f"Sanity check - scikit-learn KNN accuracy: {(sk_pred == y_test).mean():.4f} "
                  f"(agrees with ours on {(sk_pred == y_pred).mean() * 100:.1f}% of test samples)"]
except ImportError:
    pass

report = "\n".join(lines)
print("\n" + report)
with open("knn_results.txt", "w") as f:
    f.write(report + "\n")

# ================= 6. CONFUSION MATRIX PLOT =================
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n_classes), activity_names, rotation=45, ha="right")
    ax.set_yticks(range(n_classes), activity_names)
    for i in range(n_classes):
        for j in range(n_classes):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted activity")
    ax.set_ylabel("True activity")
    ax.set_title(f"KNN confusion matrix (k = {args.k}, accuracy = {accuracy:.3f})")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig("knn_confusion_matrix.png", dpi=150)
    print("\nSaved -> knn_results.txt and knn_confusion_matrix.png")
except ImportError:
    print("\nSaved -> knn_results.txt (install matplotlib for the confusion matrix plot)")
