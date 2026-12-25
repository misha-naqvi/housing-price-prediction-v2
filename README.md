# Housing Price Prediction v2 — Leak-Free ML Pipeline

An independent machine learning project by **Misha Naqvi**: predicting house
prices with four algorithms on two datasets, built around a clean,
leak-free experiment pipeline.

This is the second iteration of my housing price work. I rebuilt the
pipeline to fix the methodology issues I spotted in my first version:
scaling is now fitted on training data only, every hyperparameter is
selected on a validation split (the test set is touched once, at the end),
classification uses proper classifiers, and the data ships with the repo
instead of being downloaded at runtime.

## What it does

- **Datasets:** Boston Housing (506 records) and Ames Housing (2,930 records)
- **Tasks:** regression (predict the price) and classification
  (above / below median price)
- **Models:** K-Nearest Neighbors, Decision Tree, Neural Network (MLP), and
  **Kernel Ridge Regression implemented from scratch** — linear, polynomial
  (degrees 1–6) and RBF kernels, written as a scikit-learn-compatible
  estimator so it runs inside a `Pipeline`
- **Method:** 70/15/15 train/validation/test split, MinMax scaling inside
  the pipeline (fitted on train only), grid search over k, tree depth, MLP
  architecture, kernel degree/sigma and regularisation strength — all
  selected on validation performance

## Results (test set)

| Dataset | Best regression model | Test R² | Best classifier | Test accuracy |
|---|---|---|---|---|
| Boston Housing | Decision Tree (depth 6) | **0.8197** | MLP (128, 64, 32) | **0.8816** |
| Ames Housing | MLP (128, 64, 32) | **0.8545** | MLP (64, 64) | **0.9205** |

The from-scratch Kernel Ridge Regression is a close second on Ames
(R² 0.8537, polynomial kernel degree 4). Full per-model numbers are in
[`results/results.csv`](results/results.csv) and the write-up is in
[`report/Housing-Price-Prediction-v2-Report.pdf`](report/Housing-Price-Prediction-v2-Report.pdf).

![Model comparison](results/model_comparison.png)

## Key findings

- Dataset size drives the winner: the Decision Tree wins on the small
  Boston set, the Neural Network wins on the larger Ames set.
- Polynomial kernels beat linear and RBF kernels on both datasets.
- Fixing the scaling leakage lowered the Ames headline R² slightly
  (0.87 → 0.85) — a more honest number, and the point of this rebuild.

## Project structure

```
main.py        Experiment runner: load, split, tune on validation, test once
krr.py         Kernel Ridge Regression from scratch (sklearn-compatible)
data/          Boston and Ames housing datasets
results/       results.csv / results.json / model comparison chart
report/        Project report (PDF)
```

## How to run

```bash
pip install -r requirements.txt
python main.py
```

Requirements: Python 3.10+, pandas, NumPy, Matplotlib, Seaborn, scikit-learn.

## Author

Misha Naqvi — Data Analyst / AI Engineer.
[LinkedIn](https://www.linkedin.com/in/misha-naqvi-4b8248244) ·
[GitHub](https://github.com/misha-naqvi)
