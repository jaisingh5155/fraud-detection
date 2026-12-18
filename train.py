"""
Credit Card Fraud Detection - training script.

Dataset: Kaggle "Credit Card Fraud Detection" (ULB) -> save as creditcard.csv
Run:     python train.py
"""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    PrecisionRecallDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

# ---------------------------------------------------------------
# 1. Explore
# ---------------------------------------------------------------
df = pd.read_csv("creditcard.csv")
print("Shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Class distribution:\n", df["Class"].value_counts())
print("Fraud rate: {:.4f}%".format(df["Class"].mean() * 100))

df["Class"].value_counts().plot(kind="bar", title="Class distribution (0 = legit, 1 = fraud)")
plt.tight_layout()
plt.savefig("class_distribution.png")
plt.close()

# ---------------------------------------------------------------
# 2. Split first (stratified), so resampling never touches test data
# ---------------------------------------------------------------
X = df.drop(columns="Class")
y = df["Class"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# Scale only Time and Amount; V1-V28 are already scaled (PCA output)
prep = ColumnTransformer(
    [("scale", StandardScaler(), ["Time", "Amount"])],
    remainder="passthrough",
)

# ---------------------------------------------------------------
# 3-5. Models: baseline, class weights, SMOTE, Random Forest
# ---------------------------------------------------------------
models = {
    "LogReg (baseline)": Pipeline([
        ("prep", prep),
        ("clf", LogisticRegression(max_iter=1000)),
    ]),
    "LogReg (class_weight)": Pipeline([
        ("prep", prep),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
    "LogReg (SMOTE)": Pipeline([
        ("prep", prep),
        ("smote", SMOTE(random_state=RANDOM_STATE)),  # applied only during fit
        ("clf", LogisticRegression(max_iter=1000)),
    ]),
    "RandomForest (class_weight)": Pipeline([
        ("prep", prep),
        ("clf", RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )),
    ]),
}

# ---------------------------------------------------------------
# 6. Evaluate (no accuracy: it is misleading on 0.17% fraud)
# ---------------------------------------------------------------
results = []
fitted = {}
fig, ax = plt.subplots(figsize=(7, 5))

for name, model in models.items():
    print("\n" + "=" * 60)
    print("Training:", name)
    model.fit(X_train, y_train)
    fitted[name] = model

    preds = model.predict(X_test)
    scores = model.predict_proba(X_test)[:, 1]
    pr_auc = average_precision_score(y_test, scores)

    print(classification_report(y_test, preds, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))
    print("PR-AUC:", round(pr_auc, 4))

    report = classification_report(y_test, preds, output_dict=True)["1"]
    results.append({
        "model": name,
        "precision": round(report["precision"], 4),
        "recall": round(report["recall"], 4),
        "f1": round(report["f1-score"], 4),
        "pr_auc": round(pr_auc, 4),
    })
    PrecisionRecallDisplay.from_predictions(y_test, scores, name=name, ax=ax)

ax.set_title("Precision-Recall curves")
plt.tight_layout()
plt.savefig("pr_curves.png")
plt.close()

summary = pd.DataFrame(results).sort_values("pr_auc", ascending=False)
print("\n" + "=" * 60)
print(summary.to_string(index=False))
summary.to_csv("results.csv", index=False)

# ---------------------------------------------------------------
# Save the best model by PR-AUC (pipeline includes the scaler)
# ---------------------------------------------------------------
best_name = summary.iloc[0]["model"]
joblib.dump(fitted[best_name], "fraud_model.joblib")
print("\nSaved best model:", best_name, "-> fraud_model.joblib")
