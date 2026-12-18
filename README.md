# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions on a highly imbalanced dataset, with a Streamlit app for live predictions.

![App screenshot](screenshots/app.png)

## Problem

Fraud is rare but costly. In this dataset only **0.17%** of transactions are fraudulent, so a model that always predicts "legitimate" scores 99.8% accuracy while catching zero fraud. This project compares ways of handling that imbalance and evaluates models with metrics that actually matter: precision, recall, F1 and PR-AUC.

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB, Kaggle)

- 284,807 transactions, 492 frauds (0.1727%)
- Features: `Time`, `Amount`, and `V1`-`V28` (anonymized PCA components)
- The dataset is not included in this repo. Download `creditcard.csv` from Kaggle and place it in the project folder.

## Approach

1. Explored the data and confirmed severe class imbalance (no missing values).
2. Made a stratified 80/20 train/test split **before** any resampling to avoid data leakage.
3. Scaled `Time` and `Amount` with `StandardScaler` inside a pipeline.
4. Compared four models:
   - Logistic Regression (baseline)
   - Logistic Regression with `class_weight="balanced"`
   - Logistic Regression with SMOTE (applied to training data only)
   - Random Forest with `class_weight="balanced_subsample"`
5. Evaluated on the held-out test set (56,962 transactions, 98 frauds) using precision, recall, F1, confusion matrix and PR-AUC. Accuracy is deliberately ignored.

## Results

Metrics are for the fraud class on the test set.

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| **Random Forest (class_weight)** | **0.9615** | 0.7653 | **0.8523** | **0.8472** |
| Logistic Regression (baseline) | 0.8289 | 0.6429 | 0.7241 | 0.7432 |
| Logistic Regression (SMOTE) | 0.0580 | 0.9184 | 0.1092 | 0.7249 |
| Logistic Regression (class_weight) | 0.0610 | 0.9184 | 0.1144 | 0.7159 |

Random Forest confusion matrix: 75 frauds caught, 23 missed, 3 false alarms, 56,861 legitimate transactions correctly passed.

### Key takeaways

- **Random Forest performed best overall**, with high precision (96%) and the best PR-AUC.
- **Class weighting and SMOTE raised recall to 92% but dropped precision to about 6%**, meaning roughly 1,400 false alarms to catch 90 frauds. This is the core precision/recall trade-off: a bank must balance missed fraud against the cost of blocking legitimate customers.
- The decision threshold is adjustable in the app, so the trade-off can be explored live.

## Project structure

```
fraud-detection/
├── train.py            # trains and compares models, saves the best one
├── app.py              # Streamlit app
├── requirements.txt
├── results.csv         # model comparison table
├── class_distribution.png
├── pr_curves.png
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
python train.py                    # creates fraud_model.joblib
python -m streamlit run app.py     # launches the app
```

The app has two tabs:

- **Single transaction:** enter feature values (or load a random example from the dataset) and get a fraud probability.
- **Upload CSV:** score many transactions at once and download the results.

A sidebar slider controls the fraud threshold.

## Limitations and future work

- The test set contains only 98 frauds, so metrics can shift noticeably with small changes.
- The Random Forest uses near-default hyperparameters. Next steps: hyperparameter search with cross-validation, threshold tuning, and trying gradient boosting (XGBoost / LightGBM).
- Features are anonymized, so feature-level interpretation is not possible.
- A real system would need cost-sensitive evaluation, monitoring for concept drift and a review process for flagged transactions.

## Tech stack

Python, pandas, scikit-learn, imbalanced-learn, matplotlib, Streamlit
