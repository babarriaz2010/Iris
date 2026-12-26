# Iris Flower Classification

A supervised multi-class machine learning exercise that predicts Iris flower species from measurements using a Random Forest classifier.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib and Seaborn.

## Setup and run

Use Python 3.10 or newer. From this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install pandas numpy scikit-learn matplotlib seaborn
.\.venv\Scripts\python.exe main.py
```

## Workflow

1. Load labeled flower measurements from `Iris.csv`.
2. Remove the ID column and separate features from the species target.
3. Perform a stratified 80/20 train-test split.
4. Fit a standard scaler using only training features.
5. Train a Random Forest classifier with 100 trees and random seed 42.
6. Generate predictions and export a CSV containing flower IDs and predicted species.

## Project structure

| File | Purpose |
| --- | --- |
| `main.py` | Data preparation, training and prediction |
| `Iris.csv` | Labeled Iris dataset |
| `test.csv` | Additional test data, not used by the current script |
| `my_iris_submission.csv` | Generated predictions (overwritten on each run) |

## Limitations

The current export uses the original labeled dataset for demonstration, including rows used during training, rather than an independent competition test set. Therefore, the exported predictions are not an independent evaluation. The script calculates holdout predictions, but accuracy and classification report printing are commented out.
