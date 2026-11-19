# Comparative Analysis of KNN and Decision Trees for Identifying Patterns in Fitness Data

**B351 / Q351 Research Track Final Project**
Team: Lennon Dial, Shubhra Moudgil, Shashank Upadhyay

We compare **K-Nearest Neighbors** and **Decision Trees** for classifying physical activities (walking, running, cycling, etc.) from wearable sensor data in the **PAMAP2 Physical Activity Monitoring** dataset.

---

## Project status

| # | Milestone | Due | Status |
|---|-----------|-----|--------|
| 1 | Dataset research & acquisition | Nov 13 | ✅ Done |
| 2 | Data preprocessing | Nov 20 | ✅ Done |
| 3 | KNN implementation | Nov 23 | ⬜ Next |
| 4 | Decision Tree implementation | Nov 27 | ⬜ |
| 5 | Parameter & feature experiments | Dec 4 | ⬜ |
| 6 | Algorithm comparison & analysis | Dec 7 | ⬜ |
| 7 | Final evaluation | Dec 11 | ⬜ |
| 8 | Presentation | Dec 16 | ⬜ |

---

## What's in this repo

| File | What it is |
|------|------------|
| `pamap2_prep.py` | Preprocessing script (Milestone 2). Turns the raw PAMAP2 data into clean train/test sets. |
| `pamap2_prepped.npz` | **The ready-to-use data.** Load this for KNN / Decision Tree work. |
| `pamap2_features.csv` | Same cleaned feature table as a CSV (open in Excel to look at it). |
| `Proposal_Research_Track.pdf` | Our project proposal (goals + timeline). |
| `research_PAMAP2_...` | Background research + MLA citations. |
| `pamap2/` | PAMAP2 documentation PDFs (readme, protocol, activity descriptions). |

The raw dataset (~1.3 GB of `.dat` files) is **not** in the repo because GitHub blocks files over 100 MB. **You don't need it** unless you want to re-run preprocessing. `pamap2_prepped.npz` already has everything.

---

## Setup (do this once)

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

## Using the prepped data (for KNN / Decision Trees)

```python
import numpy as np

d = np.load("pamap2_prepped.npz", allow_pickle=True)
X_train, X_test = d["X_train"], d["X_test"]   # features (already standardized)
y_train, y_test = d["y_train"], d["y_test"]   # activity labels as 0-11
activity_names = d["activity_names"]          # activity_names[label] -> e.g. "walking"
feature_names = d["feature_names"]            # names of the 124 feature columns
```

- **Train:** 6,033 windows × 124 features
- **Test:** 1,508 windows × 124 features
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
5. **Train/test split:** 80/20 stratified (same activity proportions in both); standardized using training-set stats only

**Things to keep in mind**
- PAMAP2 has **no calories-burned column**; we use heart rate + motion sensors.
- **Classes are imbalanced:** rope_jumping has 190 windows, walking/ironing have 929. Look at per-class precision/recall, not just accuracy.
- A random split puts the same people in train and test, so accuracy can look optimistic. For a harder test on unseen people, re-run preprocessing with `--split subject` (holds out subjects 105 and 106).

---

## Re-running preprocessing (optional)

Only needed if you want to change settings (window size, split type). Downloads ~650 MB.

### Mac

```bash
curl -L -o pamap2.zip "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip" && unzip -o -q pamap2.zip && unzip -o -q PAMAP2_Dataset.zip && python pamap2_prep.py
```

### Windows (PowerShell)

```powershell
curl.exe -L -o pamap2.zip "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip"; tar -xf pamap2.zip; tar -xf PAMAP2_Dataset.zip; python pamap2_prep.py
```

The download shows no percentage and looks frozen. It isn't, so let it finish (about 5–10 min).

Useful options:

```bash
python pamap2_prep.py --split subject                 # test on unseen people (105, 106)
python pamap2_prep.py --window 512                    # 5.12 s windows instead of 2.56 s
python pamap2_prep.py --data-dir path/to/PAMAP2_Dataset
```

---

## Before you push changes

```bash
git pull
git add -A
git commit -m "Describe what you did"
git push
```

Pull before you start working so you don't overwrite each other.
