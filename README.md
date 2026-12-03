# Comparative Analysis of KNN and Decision Trees for Identifying Patterns in Fitness Data

**B351 / Q351 Research Track Final Project**
Team: Lennon Dial, Shubhra Moudgil, Shashank Upadhyay

We compare **K-Nearest Neighbors** and **Decision Trees** for classifying physical activities (walking, running, cycling, etc.) from wearable sensor data in the **PAMAP2 Physical Activity Monitoring** dataset. Both algorithms are written from scratch with NumPy and checked against scikit-learn.

---

## Project status

| # | Milestone | Due 
|---|---|---
| 1 | Dataset research & acquisition | Nov 13 
| 2 | Data preprocessing | Nov 20 
| 3 | KNN implementation | Nov 23 
| 4 | Decision Tree implementation | Nov 27 
| 5 | Parameter & feature experiments | Dec 4 
| 6 | Algorithm comparison & analysis | Dec 7
| 7 | Final evaluation | Dec 11
| 8 | Presentation | Dec 16

---

## Results so far

Same data for both models: 5,050 training windows, 2,491 test windows, 124 features, 12 activities.

| | KNN (k = 5) | Decision Tree (max depth 10) |
|---|---|---|
| **Accuracy** | **94.2%** | **91.1%** |
| Macro precision | 94.5% | 90.7% |
| Macro recall | 93.5% | 90.5% |
| Macro F1 | 93.9% | 90.6% |
| Training time | none (just stores the data) | ~1 s |
| Prediction time (all 2,491 windows) | ~0.4–0.5 s | < 0.01 s |
| Check vs scikit-learn | agrees on 99.2% of predictions | 91.1% vs sklearn's 91.4% |

**F1 score per activity**

| Activity | KNN | Decision Tree |
|---|---|---|
| lying | 0.982 | 0.968 |
| sitting | 0.903 | 0.928 |
| standing | 0.890 | 0.890 |
| walking | 0.961 | 0.941 |
| running | 0.959 | 0.899 |
| cycling | 0.974 | 0.929 |
| nordic_walking | 0.977 | 0.943 |
| ascending_stairs | 0.909 | 0.824 |
| descending_stairs | 0.884 | 0.839 |
| vacuum_cleaning | 0.922 | 0.860 |
| ironing | 0.963 | 0.912 |
| rope_jumping | 0.943 | 0.934 |

**Most common mistakes**
- KNN: standing → sitting (22), vacuum_cleaning → ironing (7), ironing → standing (6)
- Decision Tree: ironing → standing (16), ascending_stairs → descending_stairs (12), standing → ironing (11)

Both models mostly confuse activities where the body is still and upright (standing, sitting, ironing), or where the motion is similar (going up vs. down stairs).

---

## What's in this repo

```
Research Project/
├── PAMAP2 Data/
│   ├── pamap2_prep.py          # Milestone 2: cleans raw data -> train/test sets
│   ├── pamap2_prepped.npz      # THE ready-to-use data (both models read this)
│   └── pamap2_features.csv     # same cleaned table as a CSV (open in Excel)
├── kNN/
│   ├── knn.py                  # Milestone 3: KNN from scratch
│   ├── knn_results.txt         # KNN report card
│   └── knn_confusion_matrix.png
├── Decision Tree/
│   ├── decision_tree.py        # Milestone 4: Decision Tree from scratch
│   └── decision_tree_results.txt
├── pamap2/                     # raw PAMAP2 dataset + its documentation PDFs
├── Proposal/
│   └── Proposal_Research_Track.pdf
├── Research Papers/            # background research + MLA citations
└── README.md
```

---

## Setup

You need **Python 3.9+** and **Git**.

### Mac

```bash
git clone https://github.com/Shashankupadhyay2024/Research-AI.git && cd Research-AI && python3 -m venv .venv && source .venv/bin/activate && pip install pandas numpy scikit-learn matplotlib
```

Every time you open a new terminal to work on the project:

```bash
cd Research-AI && source .venv/bin/activate
```

### Windows (PowerShell)

```powershell
git clone https://github.com/Shashankupadhyay2024/Research-AI.git; cd Research-AI; py -m venv .venv; .venv\Scripts\Activate.ps1; pip install pandas numpy scikit-learn matplotlib
```

If you get an error about running scripts being disabled, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Every time you open a new terminal to work on the project:

```powershell
cd Research-AI; .venv\Scripts\Activate.ps1
```

You'll know it's active when you see `(.venv)` at the start of your terminal line.

---

## Running the models

From the project folder, with `.venv` active:

```bash
python kNN/knn.py && python "Decision Tree/decision_tree.py"
```

Each one prints its results and saves them in its own folder. Settings you can change (useful for Milestone 5):

```bash
python kNN/knn.py --k 7                                   # number of neighbors (default 5)
python "Decision Tree/decision_tree.py" --max_depth 15    # max questions deep (default 10)
python "Decision Tree/decision_tree.py" --min_samples_split 10   # smallest group to split (default 5)
```

---

## How the models work

**KNN (`kNN/knn.py`)**
1. "Training" just stores the 5,050 training windows.
2. For each test window, it computes the Euclidean distance to every training window (all at once with a matrix multiply, in batches of 500).
3. It takes the 5 closest and lets them vote. On a tie, it drops the farthest neighbor and votes again.

**Decision Tree (`Decision Tree/decision_tree.py`)**
1. At each node it tries every feature and every threshold, and keeps the yes/no question ("is feature ≤ t?") with the lowest weighted **entropy** (the purest split).
2. It repeats on each side, stopping at depth 10, at groups smaller than 5, or when a group is all one activity. A leaf predicts the majority activity.
3. To predict, each test window follows the questions down to a leaf.

Both scripts use the same evaluation code: confusion matrix, accuracy, and per-class and macro precision, recall and F1.

---

## Using the prepped data in your own code

```python
import numpy as np

d = np.load("PAMAP2 Data/pamap2_prepped.npz", allow_pickle=True)
X_train, X_test = d["X_train"], d["X_test"]   # features (already standardized)
y_train, y_test = d["y_train"], d["y_test"]   # activity labels as 0-11
activity_names = d["activity_names"]          # activity_names[label] -> e.g. "walking"
feature_names = d["feature_names"]            # names of the 124 feature columns
```

- **Train:** 5,050 windows × 124 features
- **Test:** 2,491 windows × 124 features
- **12 activities:** lying, sitting, standing, walking, running, cycling, nordic_walking, ascending_stairs, descending_stairs, vacuum_cleaning, ironing, rope_jumping

---

## What preprocessing did (Milestone 2)

1. **Loaded** 9 subjects from `PAMAP2_Dataset/Protocol/` → 2,872,533 rows (100 Hz sensor readings).
2. **Removed irrelevant data**
   - 929,661 rows with activity 0 (transitions between activities; dataset readme says discard)
   - 21 columns: orientation (readme says invalid) and the ±6g accelerometer (saturates; kept the ±16g one)
3. **Handled missing values**
   - Heart rate (1.76M missing, it's recorded at ~9 Hz vs 100 Hz): interpolated within each subject
   - ~22K sensor dropouts: short gaps interpolated, 140 rows with long gaps dropped → **0 missing values**
4. **Extracted features + labels:** cut data into 2.56-second windows (256 samples); for each of 31 measurements (heart rate + temperature, accelerometer, gyroscope, magnetometer on hand/chest/ankle) computed mean, std, min, max → **7,541 windows × 124 features**
5. **Train/test split:** 67/33 stratified (same activity proportions in both); standardized using training-set stats only

**Things to keep in mind**
- PAMAP2 has **no calories-burned column**; we use heart rate + motion sensors.
- **Classes are imbalanced:** rope_jumping has 190 windows, walking/ironing have 929. Look at per-class precision/recall, not just accuracy.
- A random split puts the same people in train and test, so accuracy can look optimistic. For a harder test on unseen people, re-run preprocessing with `--split subject` (holds out subjects 105 and 106).

---

## Re-running preprocessing (optional)

Only needed if you want to change settings (window size, split type). Downloads ~650 MB.

### Mac

```bash
mkdir -p pamap2 && cd pamap2 && curl -L -o pamap2.zip "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip" && unzip -o -q pamap2.zip && unzip -o -q PAMAP2_Dataset.zip && cd .. && python "PAMAP2 Data/pamap2_prep.py" --test-size 0.33
```

### Windows (PowerShell)

```powershell
mkdir -Force pamap2; cd pamap2; curl.exe -L -o pamap2.zip "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip"; tar -xf pamap2.zip; tar -xf PAMAP2_Dataset.zip; cd ..; python "PAMAP2 Data/pamap2_prep.py" --test-size 0.33
```

The download shows no percentage and looks frozen. It isn't, so let it finish (about 5–10 min).

The script's default split is 80/20. Keep `--test-size 0.33` to recreate the current 67/33 data. Other useful options:

```bash
python "PAMAP2 Data/pamap2_prep.py" --test-size 0.33 --split subject   # test on unseen people (105, 106)
python "PAMAP2 Data/pamap2_prep.py" --test-size 0.33 --window 512      # 5.12 s windows instead of 2.56 s
```

---

## Before you push changes

```bash
git pull --no-rebase --no-edit origin main
git add -A
git commit -m "Describe what you did"
git push
```

Pull before you start working so you don't overwrite each other.
