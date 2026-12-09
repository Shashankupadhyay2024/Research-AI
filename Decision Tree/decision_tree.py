"""
Milestone 4: Decision Tree Implementation - B351/Q351 Final Project

"""
import argparse
import os
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

p = argparse.ArgumentParser()
p.add_argument("--data", default=os.path.join(HERE, "..", "PAMAP2 Data", "pamap2_prepped.npz"))
p.add_argument("--max_depth", type=int, default=10, help="maximum depth of the tree")
p.add_argument("--min_samples_split", type=int, default=5, help="minimum samples required to split a node")
args = p.parse_args()

# LOAD THE PREPPED DATA
d = np.load(args.data, allow_pickle=True)
X_train, X_test = d["X_train"], d["X_test"]
y_train, y_test = d["y_train"], d["y_test"]
activity_names = d["activity_names"]
n_classes = len(activity_names)
print(f"Train: {X_train.shape} | Test: {X_test.shape} | Classes: {n_classes} | Max Depth = {args.max_depth} | Min Samples Split = {args.min_samples_split}")

# THE DECISION TREE CLASSIFIER
class DecisionTree:
    """
    Asking a series of questions to split the data until it reaches a leaf node.
    Asks questions in from of "is feature k <= threshold?"

    At each node:
        1. try every feature and every possible threshold
        2. pick split that makes the two sides as "pure" as possible (lowest entropy)
        3. repeat on left and right halves until hit a stopping rule.
    """

    def __init__(self, max_depth=10, min_samples_split=5):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def fit(self, X, y, n_classes):
        self.n_classes = n_classes
        self.tree = self.grow(X, y, depth=0)
        return self

    @staticmethod
    def entropy(p):
        #p: probabilities of each class
        return -np.where(p >0, p * np.log2(np.where(p>0, p, 1)), 0).sum(axis = 1)
    
    def best_split(self, X, y):
        # Entropy of a group = -sum(p * log2(p_c)). 0 means all one class.

        n, n_features = X.shape
        onehot = np.eye(self.n_classes)[y]  # one-hot encoding of labels
        total = onehot.sum(axis=0)  # total count of each class
        n_left = np.arange(1, n)[:, None] #left group sizes
        n_right = n - n_left #right group sizes

        best_feature, best_threshold, best_entropy = None, None, np.inf

        for feature in range(n_features):
            order = np.argsort(X[:, feature]) # sort indices by feature values
            xs = X[order, feature] # sorted feature values
            left = np.cumsum(onehot[order], axis=0)[:-1] # count of one-hot labels for left group
            right = total - left # count of one-hot labels for right group
            entropy_left = self.entropy(left / n_left) # entropy of left group
            entropy_right = self.entropy(right / n_right) # entropy of right group
            entropy = (n_left[:, 0] / n) * entropy_left + (n_right[:, 0] / n) * entropy_right
            entropy[xs[:-1] == xs[1:]] = np.inf # can't split between equal values
            i = entropy.argmin() # index of best split
            if entropy[i] < best_entropy:
                best_entropy = entropy[i]
                best_feature = feature
                best_threshold = (xs[i] + xs[i + 1]) / 2  # midpoint between two values
        return best_feature, best_threshold, best_entropy

    def grow(self, X, y, depth):
        majority = np.bincount(y, minlength=self.n_classes).argmax() # majority class of current node
        if depth >= self.max_depth or len(y) < self.min_samples_split or len(np.unique(y)) == 1:
            return majority # leaf node
        feature, threshold, _ = self.best_split(X, y)
        if feature is None:
            return majority # leaf node
        go_left = X[:, feature] <= threshold
        return {
            "feature": feature,
            "threshold": threshold,
            "left": self.grow(X[go_left], y[go_left], depth + 1),
            "right": self.grow(X[~go_left], y[~go_left], depth + 1)
        }

    def _predict(self, x):
        node = self.tree
        while isinstance(node, dict): # while not a leaf node
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node # return majority class of leaf node

    def predict(self, X):
        return np.array([self._predict(x) for x in X])

    def depth(self, node = None):
        if node is None:
            node = self.tree
        if not isinstance(node, dict):
            return 0
        return 1 + max(self.depth(node["left"]), self.depth(node["right"]))

# EVALUATION
def confusion_matrix(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int) # row = true activity, col = predicted
    np.add.at(cm, (y_true, y_pred), 1)
    return cm

def metrics(cm):
    tp = np.diag(cm).astype(float) # true positives
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros_like(tp), where=cm.sum(axis=0) > 0) # precision = tp / (tp + fp)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros_like(tp), where=cm.sum(axis=1) > 0) # recall = tp / (tp + fn)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0) # f1 = 2 * (precision * recall) / (precision + recall)
    accuracy = tp.sum() / cm.sum() # accuracy = (tp + tn) / (tp + tn + fp + fn)
    return accuracy, precision, recall, f1

# TRAIN + PREDICTION
t0 = time.time()
tree = DecisionTree(max_depth=args.max_depth, min_samples_split=args.min_samples_split).fit(X_train, y_train, n_classes)
train_time = time.time() - t0

t1 = time.time()
y_pred = tree.predict(X_test)
test_time = time.time() - t1

cm = confusion_matrix(y_test, y_pred, n_classes)
accuracy, precision, recall, f1 = metrics(cm)

# REPORT
lines = [
    f"Decision Tree results (max depth = {args.max_depth}, min samples split = {args.min_samples_split}, entropy)",
    f"Train samples: {len(X_train)} | Test samples: {len(X_test)} | Actual depth: {tree.depth()}",
    f"Training time: {train_time:.2f}s | Prediction time: {test_time:.2f}s",
    "",
    f"Accuracy: {accuracy:.4f}",
    f"Macro precision: {precision.mean():.4f}",
    f"Macro recall: {recall.mean():.4f}",
    f"Macro F1: {f1.mean():.4f}",
    "",
    f"{'Activity':<20} {'Precision':<10} {'Recall':<10} {'F1':<10}{'Support':<10}",
]
for i, name in enumerate(activity_names):
    lines.append(f"{name:<20} {precision[i]:<10.3f} {recall[i]:<10.3f} {f1[i]:<10.3f}{cm[i].sum():<10}")

off = cm.copy()
np.fill_diagonal(off, 0)
lines += ["", "Most common mistakes (true -> predicted):"]
for idx in np.argsort(off, axis=None)[::-1][:5]:
    true, pred = np.unravel_index(idx, off.shape)
    count = off[true, pred]
    if count > 0:
        lines.append(f"{activity_names[true]} -> {activity_names[pred]}: {count}")


report = "\n".join(lines)
print("\n" + report)
with open(os.path.join(HERE, "decision_tree_results.txt"), "w") as f:
    f.write(report + "\n")
print("\nSaved -> decision_tree_results.txt")

# CHARTS: CONFUSION MATRIX + TOP OF THE TREE
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) confusion matrix, same layout as KNN's so the two can be compared side by side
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
    ax.set_title(f"Decision Tree confusion matrix (max depth = {args.max_depth}, accuracy = {accuracy:.3f})")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "decision_tree_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # 2) the first 3 levels of questions the tree learned
    feature_names = d["feature_names"]
    SHOW = 3
    fig, ax = plt.subplots(figsize=(18, 7))
    ax.set_axis_off()

    def leaves(node, depth):  # how many boxes wide this part of the drawing is
        if not isinstance(node, dict) or depth == SHOW:
            return 1
        return leaves(node["left"], depth + 1) + leaves(node["right"], depth + 1)

    def draw(node, depth, x0, x1):
        x, y = (x0 + x1) / 2, -depth
        if not isinstance(node, dict):
            text, fill = f"{activity_names[node]}", "#fde3d2"
        elif depth == SHOW:
            text, fill = "more questions…", "#f2f2f2"
        else:
            text, fill = f"{feature_names[node['feature']]}\n<= {node['threshold']:.2f}?", "#dbe9fb"
        ax.text(x, y, text, ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.4", fc=fill, ec="#666666", lw=0.8))
        if isinstance(node, dict) and depth < SHOW:
            nl = leaves(node["left"], depth + 1)
            nr = leaves(node["right"], depth + 1)
            mid = x0 + (x1 - x0) * nl / (nl + nr)
            for child, a, b, word in ((node["left"], x0, mid, "yes"), (node["right"], mid, x1, "no")):
                cx = (a + b) / 2
                ax.plot([x, cx], [y - 0.15, -depth - 1 + 0.15], color="#999999", lw=1, zorder=0)
                ax.text((x + cx) / 2, y - 0.5, word, ha="center", va="center", fontsize=8, color="#666666",
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))
                draw(child, depth + 1, a, b)

    draw(tree.tree, 0, 0, leaves(tree.tree, 0))
    ax.set_xlim(-0.2, leaves(tree.tree, 0) + 0.2)
    ax.set_ylim(-SHOW - 0.5, 0.5)
    ax.set_title("First 3 levels of questions the Decision Tree learned (values are standardized)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "decision_tree_top_levels.png"), dpi=150)
    plt.close(fig)
    print("Saved -> decision_tree_confusion_matrix.png and decision_tree_top_levels.png")
except ImportError:
    print("Install matplotlib to also save the charts")
