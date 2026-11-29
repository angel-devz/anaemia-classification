# Training script generated from anaemiaclfn.ipynb (cells 1-4).
# Downloads the dataset, runs EDA, trains models, saves anaemia_model.pkl.
import matplotlib
matplotlib.use("Agg")  # no pop-up windows; plots are saved as PNG files
import matplotlib.pyplot as _plt
_n = [0]
def _show(*a, **k):
    _n[0] += 1
    _plt.savefig(f"plot_{_n[0]}.png", bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
display = print

# ===== 1. Setup: install libraries & download the Anaemia dataset from Kaggle =====

import os, glob, kagglehub
import pandas as pd
import numpy as np

path = kagglehub.dataset_download("biswaranjanrao/anemia-dataset")
csv_file = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)[0]
df = pd.read_csv(csv_file)
df.to_csv("anaemia.csv", index=False)   # local copy
print("Dataset:", csv_file, "| shape:", df.shape)
df.head()

# ===== 2. Exploratory Data Analysis =====
import matplotlib.pyplot as plt
import seaborn as sns

print(df.info())
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicates:", df.duplicated().sum())
print("\nClass balance (Result: 0 = Not Anaemic, 1 = Anaemic):\n", df["Result"].value_counts())
display(df.describe())

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
sns.countplot(x="Result", data=df, ax=axes[0, 0]); axes[0, 0].set_title("Target distribution")
for ax, col in zip(axes.flatten()[1:], ["Hemoglobin", "MCH", "MCHC", "MCV"]):
    sns.histplot(data=df, x=col, hue="Result", kde=True, ax=ax); ax.set_title(col)
sns.countplot(x="Gender", hue="Result", data=df, ax=axes[1, 2]); axes[1, 2].set_title("Gender (0 = Male, 1 = Female)")
plt.tight_layout(); plt.show()

plt.figure(figsize=(7, 5))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f"); plt.title("Correlation heatmap"); plt.show()

# ===== 3. Train & compare multiple ML models =====
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

FEATURES = ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"]
df = df.drop_duplicates()
X, y = df[FEATURES], df["Result"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting":   GradientBoostingClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "SVM":                 SVC(random_state=42),
    "KNN":                 KNeighborsClassifier(n_neighbors=5),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows, fitted = [], {}
for name, clf in models.items():
    pipe = Pipeline([("scaler", StandardScaler()), ("model", clf)])
    cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy").mean()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    fitted[name] = pipe
    rows.append({"Model": name, "CV Accuracy": cv_acc,
                 "Test Accuracy": accuracy_score(y_test, pred),
                 "Precision": precision_score(y_test, pred),
                 "Recall": recall_score(y_test, pred),
                 "F1": f1_score(y_test, pred)})

results = pd.DataFrame(rows).sort_values(["F1", "CV Accuracy"], ascending=False, kind="stable").reset_index(drop=True)
display(results.round(4))
best_name = results.loc[0, "Model"]
best_model = fitted[best_name]
print("Best model:", best_name)

# ===== 4. Evaluate the best model & save it =====
import joblib
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

pred = best_model.predict(X_test)
print(f"Best model: {best_name}\n")
print(classification_report(y_test, pred, target_names=["Not Anaemic", "Anaemic"]))
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Not Anaemic", "Anaemic"], cmap="Blues")
plt.title(f"Confusion matrix - {best_name}"); plt.show()

# Feature importance (if the model supports it)
m = best_model.named_steps["model"]
if hasattr(m, "feature_importances_"):
    pd.Series(m.feature_importances_, index=FEATURES).sort_values().plot.barh(title="Feature importance"); plt.show()

joblib.dump({"model": best_model, "features": FEATURES, "name": best_name,
             "accuracy": float(accuracy_score(y_test, pred))}, "anaemia_model.pkl")
print("Saved -> anaemia_model.pkl")

# Quick sanity test: female, Hb 9.5 (low)  vs  male, Hb 15.2 (normal)
sample = pd.DataFrame([[1, 9.5, 22.0, 29.5, 80.0], [0, 15.2, 28.0, 33.0, 90.0]], columns=FEATURES)
print(sample.assign(Prediction=["Anaemic" if p else "Not Anaemic" for p in best_model.predict(sample)]))
