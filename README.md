<div align="center">

# 🍷 MSCS-634 Lab 2

### Classification Using KNN and RNN Algorithms

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-Academic-2ea44f?style=for-the-badge)](https://github.com/)

**Advanced Big Data and Data Mining (MSCS-634-B01) · Second Bi-term · Summer 2026**

<br />

| | |
|---|---|
| **Author** | Abhishek Vishwakarma |
| **Instructor** | Dr. Satish Penmatsa |
| **Institution** | University of the Cumberlands |
| **Date** | Jul 19, 2026 |

</div>

---

## Overview

This lab compares two distance-based classifiers — **K-Nearest Neighbors (KNN)** and **Radius Neighbors (RNN)** — on the [Wine dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) from scikit-learn. The dataset contains **178 wine samples** across **3 classes**, described by **13 chemical features** (alcohol, proline, color intensity, and more).

The goal is to measure how parameter choices (`k` for KNN, `radius` for RNN) affect classification accuracy and determine which algorithm is better suited for this data.

---

## Table of Contents

- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Key Insights](#key-insights)
- [When to Use KNN vs RNN](#when-to-use-knn-vs-rnn)
- [Challenges & Decisions](#challenges--decisions)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)

---

## Dataset

| Property | Value |
|:---------|------:|
| Total samples | 178 |
| Features | 13 |
| Classes | 3 |
| Train / Test split | 80% / 20% (142 / 36) |
| Split strategy | Stratified (`random_state=42`) |

**Class distribution**

| Class | Samples | Share |
|:------|--------:|------:|
| Class 0 | 59 | 33.1% |
| Class 1 | 71 | 39.9% |
| Class 2 | 48 | 27.0% |

---

## Methodology

```
Wine Dataset (sklearn)
        │
        ▼
  80/20 Stratified Split
        │
   ┌────┴────┐
   ▼         ▼
 Train      Test
 (142)      (36)
   │         │
   ├─ KNN  → k ∈ {1, 5, 11, 15, 21}
   │
   └─ RNN  → radius ∈ {350, 400, 450, 500, 550, 600}
             │
             ▼
      Accuracy Comparison
```

| Step | Description |
|:-----|:------------|
| **1. Load & Explore** | Load Wine dataset, review features and class balance |
| **2. KNN** | Train `KNeighborsClassifier` for each k value |
| **3. RNN** | Train `RadiusNeighborsClassifier` for each radius |
| **4. Visualize** | Plot accuracy trends and compare best-performing models |

---

## Results

### Best Model Summary

| Model | Best Parameter | Test Accuracy | Verdict |
|:------|:---------------|:-------------:|:--------|
| **KNN** | `k = 5` | **80.56%** | Winner |
| **RNN** | `radius = 350` | **72.22%** | — |

> KNN outperformed RNN by **8.34 percentage points** at each model's best configuration.

---

### KNN — Accuracy by k

| k | Accuracy | Performance |
|:--|:--------:|:------------|
| 1 | 77.78% | `███████████████░░░░░` |
| **5** | **80.56%** | `████████████████░░░░` |
| **11** | **80.56%** | `████████████████░░░░` |
| **15** | **80.56%** | `████████████████░░░░` |
| **21** | **80.56%** | `████████████████░░░░` |

```
Accuracy (%)
81 ┤          ●───●───●───●
80 ┤      ●
78 ┤  ●
   └──────────────────────────
     1   5  11  15  21   k
```

---

### RNN — Accuracy by Radius

| Radius | Accuracy | Performance |
|:-------|:--------:|:------------|
| **350** | **72.22%** | `██████████████░░░░░░` |
| 400 | 69.44% | `█████████████░░░░░░░` |
| 450 | 69.44% | `█████████████░░░░░░░` |
| 500 | 69.44% | `█████████████░░░░░░░` |
| 550 | 66.67% | `█████████████░░░░░░░` |
| 600 | 66.67% | `█████████████░░░░░░░` |

```
Accuracy (%)
72 ┤  ●
70 ┤      ●───●───●
67 ┤                  ●───●
   └──────────────────────────
    350 400 450 500 550 600  radius
```

---

### Head-to-Head Comparison

| Metric | KNN (k = 5) | RNN (radius = 350) |
|:-------|:-----------:|:------------------:|
| Test accuracy | **80.56%** | 72.22% |
| Misclassifications (of 36) | 7 | 10 |
| Parameter sensitivity | Low (stable for k ≥ 5) | High (drops as radius grows) |
| Best use case | General classification | Fixed spatial neighborhoods |

---

## Key Insights

- **KNN is the stronger model** for this dataset, reaching 80.56% accuracy with k ≥ 5.
- **k = 1 overfits** (77.78%) — a single nearest neighbor is too sensitive to noise on a small dataset.
- **Accuracy stabilizes at k = 5** and holds through k = 21, indicating a good bias-variance tradeoff without heavy smoothing.
- **RNN peaks at radius = 350** (72.22%) and declines as radius increases — larger neighborhoods pull in distant, less relevant samples.
- **Feature scale matters for RNN** — unscaled features like *proline* (278–1680) dominate Euclidean distance, shaping how radius-based neighborhoods form.

---

## When to Use KNN vs RNN

| Scenario | Recommended | Reason |
|:---------|:------------|:-------|
| Unknown or varying local density | **KNN** | Always uses exactly k neighbors |
| Fixed spatial context (e.g., geo data) | **RNN** | Radius defines a meaningful physical boundary |
| Small datasets with noise | **KNN** (k > 1) | Averaging neighbors reduces overfitting |
| Need consistent neighbor count per prediction | **KNN** | RNN may return few or many neighbors per point |
| This Wine dataset | **KNN** (k ≥ 5) | Higher accuracy and more stable across parameters |

---

## Challenges & Decisions

<details>
<summary><strong>Feature scaling</strong></summary>

<br />

Wine features span very different ranges — *proline* goes from 278 to 1680 while *hue* ranges from 0.5 to 1.7. The lab-specified radius values (350–600) align with unscaled magnitudes, so models were trained on **raw features without StandardScaler**. Applying scaling would require much smaller radius values and change RNN behavior significantly.

</details>

<details>
<summary><strong>Small test set</strong></summary>

<br />

With only **36 test samples**, each misclassification shifts accuracy by ~2.8%. Cross-validation would give more robust estimates in a production setting.

</details>

<details>
<summary><strong>Predefined parameter ranges</strong></summary>

<br />

The lab uses fixed k and radius values rather than grid search. In practice, `GridSearchCV` with cross-validation would systematically find optimal hyperparameters.

</details>

---

## Project Structure

```
MSCS_634_Lab_2/
├── MSCS_634_Lab_2.ipynb   # Full lab notebook with code, plots, and analysis
├── README.md              # Project documentation (this file)
└── requirements.txt       # Python dependencies
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- pip

### Installation

```bash
git clone https://github.com/<your-username>/MSCS_634_Lab_2.git
cd MSCS_634_Lab_2
pip install -r requirements.txt
```

### Run the Notebook

```bash
jupyter notebook MSCS_634_Lab_2.ipynb
```

Or with JupyterLab:

```bash
jupyter lab MSCS_634_Lab_2.ipynb
```

---

<div align="center">

**University of the Cumberlands · MSCS-634 · Summer 2026**

*Submitted by Abhishek Vishwakarma*

</div>
