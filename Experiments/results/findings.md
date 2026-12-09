# Milestone 5: Parameter & Feature Experiments

How we tested: we set aside 20% of the training data (1,008 windows) as a **validation set** and used it to pick the best settings. The model learned from the other 4,042. The **test set** (2,491 windows) was only used to report results, never to choose settings. To reproduce everything, run `python Experiments/experiments.py`, which takes about a minute.

## Final results with the best settings

| Model | Settings (chosen on validation) | Test accuracy | Test macro F1 |
|---|---|---|---|
| KNN | k = 1 | **95.3%** | 95.0% |
| Decision Tree | max depth = 10, min samples split = 5 | **91.1%** | 90.6% |

Tuning moved KNN from 94.2% (k = 5) to 95.3% (k = 1). The tree's starting settings were already the best ones.

---

## 1. KNN: different k values
Files: `k_values.csv`, `k_values.png`

| k | 1 | 3 | 5 | 7 | 9 | 11 | 15 | 21 |
|---|---|---|---|---|---|---|---|---|
| Validation accuracy | **94.5%** | 93.9% | 93.0% | 92.6% | 92.1% | 92.1% | 91.6% | 91.3% |

**What we found:** Accuracy went down steadily as k went up, so the best setting was k = 1: copy the single closest training window. This is unusual, since k = 1 normally overfits. Our guess is that windows cut from the same recording, only seconds apart, are nearly identical. Because our split is random, the closest training window is often a "twin" of the test window from the same person. That probably makes these scores look better than they would be on a brand-new person.

## 2. Decision Tree: depth and min samples split
Files: `tree_configs.csv`, `tree_depth.png`, `tree_settings_grid.png`

| Max depth | 3 | 5 | 8 | **10** | 15 | 20 | no limit |
|---|---|---|---|---|---|---|---|
| Training accuracy (min split 5) | 65.7% | 89.7% | 97.0% | 98.5% | 98.9% | 99.0% | 99.0% |
| Validation accuracy (min split 5) | 64.5% | 86.7% | 90.2% | **90.9%** | 90.5% | 90.3% | 90.3% |

**What we found:** Shallow trees underfit: with 3 questions the tree gets only about 65% right. Validation accuracy peaks at depth 10 and then dips slightly, while training accuracy keeps climbing to 99–100%. That widening gap is overfitting: the tree starts memorizing the training windows. Even with no depth limit, the tree stops growing on its own at about 16 levels. A big min samples split (50) cost 2–3 points, so stopping too early hurts too.

## 3. Which measurements matter
Files: `feature_groups.csv`, `feature_groups.png` (test accuracy, best settings)

| Features used | # | KNN | Tree |
|---|---|---|---|
| All features | 124 | 95.3% | 91.1% |
| Everything except heart rate | 120 | 95.3% | 91.8% |
| Averages only (mean) | 31 | 94.2% | 92.0% |
| Accelerometers only | 36 | 93.1% | 88.3% |
| Ankle sensor only | 40 | 91.7% | 86.8% |
| Chest sensor only | 40 | 91.0% | 89.0% |
| Hand sensor only | 40 | 89.2% | 83.8% |
| Temperature only | 12 | 87.9% | **94.9%** |
| Gyroscopes only | 36 | 76.0% | 73.6% |
| Heart rate only | 4 | 31.2% | 38.5% |

**What we found:** Motion sensors do the real work. Accelerometers alone reach 93%, and any single body location reaches 84–92%. Heart rate alone is weak (31–39%), and removing it changed nothing for KNN. Averages alone, just 31 numbers, are almost as good as all 124. The big surprise is that **skin temperature alone gave the tree its best score (94.9%)**. Temperature barely moves within an activity, but it slowly drifts during a recording, and every person did the activities in the same order. So the tree is most likely recognizing *when in the session* a window was recorded, not the activity itself. That is a shortcut, not real understanding.

## 4. Training-set size
Files: `training_size.csv`, `training_size.png` (average of 5 random picks for each size, same test set)

| Training data | 10% (505) | 25% (1,264) | 50% (2,524) | 75% (3,786) | 100% (5,050) |
|---|---|---|---|---|---|
| KNN | 89.4% | 92.5% | 94.1% | 95.0% | 95.3% |
| Decision Tree | 82.0% | 86.6% | 89.7% | 91.2% | 91.1% |

**What we found:** Both models improve with more data, but the gains shrink. Going from 10% to 50% adds about 5–8 points, while going from 75% to 100% adds almost nothing. KNN handles small data much better: with only 25% of the data (92.5%) it beats the tree trained on 75% (91.2%). The tree's results also varied more from pick to pick at small sizes.

---

## What this means for Milestone 6
- KNN wins on accuracy at every setting, every training size and almost every sensor group. The tree is faster at predicting and its rules can be read.
- Two results (k = 1 winning and temperature alone scoring 95%) suggest the random split lets models match windows from the same recording. To check this, re-run preprocessing with `--split subject` (test on people the model has never seen) and run the experiments again. Scores will likely drop, but they will be more honest.
