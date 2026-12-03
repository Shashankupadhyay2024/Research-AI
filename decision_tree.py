"""
Milestone 4: Decision Tree Implementation - B351/Q351 Final Project

"""
import argparse
import time

import numpy as np
import pandas as pd

DATA_PATH = "pamap2_prepped.npz"
TARGET_COL = "activity"
POSITIVE_CLASS = 0  # the class we want to predict (0 = lying, 1 = sitting, etc.)
PARAMS = {
    "max_depth": 10,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": None,
}

# ================= 1. LOAD THE PREPPED DATA =================
def load_data(path=DATA_PATH):
    d = np.load(path, allow_pickle=True)
    X_train, X_test = d["X_train"], d["X_test"]
    y_train, y_test = d["y_train"], d["y_test"]
    activity_names = d["activity_names"]
    n_classes = len(activity_names)
    print(f"Train: {X_train.shape} | Test: {X_test.shape} | Classes: {n_classes}")
    return X_train, X_test, y_train, y_test, activity_names

def train_test_split(X, y, test_size=0.2, seed=42):
    idx = np.random.default_rng(seed).permutation(len(X))
    n_test = int(round(len(y) * test_size))
    test, train = idx[:n_test], idx[n_test:]
    return X[train], X[test], y[train], y[test]

# ================= 2. CALCULATE ENTROPY AND INFORMATION GAIN =================

def entropy(y):
    counts = np.unique(y, return_counts=True)[1]
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))

def information_gain(y, left_mask):
    parent_entropy = entropy(y)
    n = len(y)
    n_left = left_mask.sum()
    n_right = n - n_left
    if n_left == 0 or n_right == 0:
        return 0.0
    left_entropy = entropy(y[left_mask])
    right_entropy = entropy(y[~left_mask])
    child_entropy = (n_left / n) * left_entropy + (n_right / n) * right_entropy
    return parent_entropy - child_entropy

def best_split(X, y):
    best_gain = 0.0
    best_feature = None
    best_threshold = None
    for feature in range(X.shape[1]):
        thresholds = np.unique(X[:, feature])
        for threshold in thresholds:
            left_mask = X[:, feature] <= threshold
            gain = information_gain(y, left_mask)
            if gain > best_gain:
                best_gain = gain
                best_feature = feature
                best_threshold = threshold
    return best_feature, best_threshold, best_gain

# ================= 3. DECISION TREE IMPLEMENTATION =================
class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def majority_class(self, y):
        values, counts = np.unique(y, return_counts=True)
        return values[np.argmax(counts)]

    def build_tree(X, y, depth=0, max_depth=PARAMS["max_depth"], min_samples_split=PARAMS["min_samples_split"], min_samples_leaf=PARAMS["min_samples_leaf"]):
        n_samples, n_features = X.shape
        if n_samples < min_samples_split or depth >= max_depth:
            return Node(value=self.majority_class(y))
        feature, threshold, gain = best_split(X, y)
        if gain == 0:
            return Node(value=self.majority_class(y))
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask
        if left_mask.sum() < min_samples_leaf or right_mask.sum() < min_samples_leaf:
            return Node(value=self.majority_class(y))
        left_node = self.build_tree(X[left_mask], y[left_mask], depth + 1, max_depth, min_samples_split, min_samples_leaf)
        right_node = self.build_tree(X[right_mask], y[right_mask], depth + 1, max_depth, min_samples_split, min_samples_leaf)
        return Node(feature=feature, threshold=threshold, left=left_node, right=right_node)

    # ================= 4. PREDICTION==================
    def predict_one(node, row):
        if node.value is not None:
            return node.value
        child = node.left if row[node.feature] <= node.threshold else node.right
        return predict_one(child, row)

    def predict(tree, X):
        return np.array([predict_one(tree, row) for row in X])

# ================= 5. EVALUATION =================
    def evaluate(y_true, y_pred):
        actual, predicted = pd.Series(y_true), pd.Series(y_pred)
        tp = np.sum((actual == 1) & (predicted == 1))
        tn = np.sum((actual == 0) & (predicted == 0))
        fp = np.sum((actual == 0) & (predicted == 1))
        fn = np.sum((actual == 1) & (predicted == 0))
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        return accuracy, precision, recall, f1
