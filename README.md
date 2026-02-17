# Sampling Assignment – Credit Card Fraud Detection

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Jupyter](https://img.shields.io/badge/Notebook-Google%20Colab-orange?logo=googlecolab)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Objective
Understand the importance of sampling techniques in handling imbalanced datasets and analyze how different sampling strategies affect the performance of various machine learning models.

---

## Dataset
- **Source:** [AnjulaMehto/Sampling_Assignment – Creditcard_data.csv](https://github.com/AnjulaMehto/Sampling_Assignment/blob/main/Creditcard_data.csv)
- **Size:** 772 rows × 31 columns
- **Features:** `Time`, `V1`–`V28` (PCA-transformed), `Amount`, `Class`
- **Class Distribution (Original):**

| Class | Label | Count | Proportion |
|-------|-------|-------|------------|
| 0 | Legitimate | 763 | ~98.84% |
| 1 | Fraud | 9 | ~1.16% |

> Severely imbalanced — **763:9 ratio**

---

## Steps Performed

### 1. Dataset Loading & EDA
- Loaded dataset from GitHub raw URL
- Verified **zero missing values** across all 31 columns
- Visualized class imbalance via bar chart and pie chart

### 2. Balancing the Dataset
- Applied **SMOTE (Synthetic Minority Oversampling Technique)** to oversample the minority (fraud) class
- **Balanced dataset shape:** `(1526, 31)` → 763 Class 0 : 763 Class 1

### 3. Sample Size Calculation
Using the statistical formula with finite population correction:

```
n = Z² · p · (1 - p) / e²
```

| Parameter | Value | Meaning |
|-----------|-------|---------|
| Z | 1.96 | 95% confidence level |
| p | 0.5 | Maximum variability |
| e | 0.05 | 5% margin of error |
| N | 1526 | Balanced population size |

- **Infinite population n:** 384
- **Finite population adjusted n:** **308** ← used as sample size

---

### 4. Five Sampling Techniques

| Sample | Technique | Description | Class Dist (0 : 1) |
|--------|-----------|-------------|-------------------|
| Sampling1 | Simple Random Sampling | Randomly selects 308 records without replacement | 145 : 163 |
| Sampling2 | Systematic Sampling | Selects every k-th record (k = N // n) | 191 : 117 |
| Sampling3 | Stratified Sampling | Maintains class proportions in the sample | 154 : 154 |
| Sampling4 | Bootstrap Sampling | Samples 308 records with replacement | 139 : 169 |
| Sampling5 | Cluster Sampling | Randomly picks entire clusters | 101 : 207 |

---

### 5. Five ML Models

| Model | Algorithm | Key Parameters |
|-------|-----------|----------------|
| M1 | Logistic Regression | `max_iter=1000` |
| M2 | Decision Tree | `random_state=42` |
| M3 | Random Forest | `n_estimators=100` |
| M4 | Support Vector Machine | `kernel='rbf'` |
| M5 | K-Nearest Neighbors | `n_neighbors=5` |

> All models trained on 80% of each sample, tested on 20%, with `StandardScaler` applied.

---

## Results – Accuracy (%)

| Model | Sampling1 | Sampling2 | Sampling3 | Sampling4 | Sampling5 |
|-------|:---------:|:---------:|:---------:|:---------:|:---------:|
| M1 – Logistic Regression | 80.65 | 91.94 | 93.55 | 93.55 | 93.55 |
| M2 – Decision Tree | 90.32 | 91.94 | 96.77 | 93.55 | 93.55 |
| M3 – Random Forest | 96.77 | **100.00** | 98.39 | 98.39 | 98.39 |
| M4 – SVM | 90.32 | 96.77 | 98.39 | **100.00** | 95.16 |
| M5 – KNN | 87.10 | 83.87 | 87.10 | **91.94** | 87.10 |

---

## Best Sampling Technique per Model

| Model | Best Sampling | Accuracy |
|-------|--------------|----------|
| M1 – Logistic Regression | Sampling3 (Stratified) | 93.55% |
| M2 – Decision Tree | Sampling3 (Stratified) | 96.77% |
| M3 – Random Forest | Sampling2 (Systematic) | **100.00%** |
| M4 – SVM | Sampling4 (Bootstrap) | **100.00%** |
| M5 – KNN | Sampling4 (Bootstrap) | 91.94% |

> 🏆 **Overall Best Model:** M3 – Random Forest  
> 🏆 **Overall Best Sampling:** Sampling2 – Systematic  
> 🏆 **Peak Accuracy:** 100.00%

---

## Discussion

- **Class imbalance:** The original dataset had an extreme 763:9 imbalance. Without correction, models would trivially predict the majority class and report misleadingly high accuracy. SMOTE was applied to fix this before sampling.

- **Random Forest (M3)** achieved the highest accuracy (100%) under Systematic Sampling. Its ensemble nature makes it robust to variance introduced by different sampling strategies — it consistently scored above 96% across all techniques.

- **SVM (M4)** also achieved 100% accuracy, but only under Bootstrap Sampling, where repeated records may reinforce decision boundaries.

- **Stratified Sampling (Sampling3)** produced the most *consistent* results across multiple models (M1, M2), since it perfectly preserves the 50:50 class balance in every sample — critical for fraud detection reliability.

- **Simple Random Sampling (Sampling1)** performed the worst overall, with M1 scoring only 80.65% — showing that uncontrolled random selection can miss important minority class patterns.

- **KNN (M5)** was the least accurate model overall, suggesting that distance-based approaches are more sensitive to the noise and class overlap introduced by SMOTE-generated synthetic samples.

---

## Conclusion

This project demonstrates the importance of handling class imbalance in machine learning tasks. Proper sampling techniques combined with suitable evaluation metrics lead to more reliable and meaningful model performance, especially in high-risk applications like fraud detection.

Key findings:
- **Random Forest** is the most reliable model for this dataset regardless of sampling technique
- **Stratified Sampling** gives the most consistent performance across multiple models
- **Simple Random Sampling** is the least reliable — it should be avoided with imbalanced data even after SMOTE

---

## How to Execute the Project

```bash
# 1. Clone the repository
git clone <repository-url>
cd <repository-name>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the main script
python main.py
```

> **Tip:** For an interactive experience, open `Sampling_Assignment.ipynb` directly in [Google Colab](https://colab.research.google.com/) — no local setup needed. The dataset loads automatically from GitHub.

---

## Files in This Repository

| File | Description |
|------|-------------|
| `Sampling_Assignment.ipynb` | Main Colab notebook with full code and outputs |
| `Creditcard_data.csv` | Original dataset |
| `README.md` | This file |

---
