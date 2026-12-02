
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATASET_PATH = Path("data/processed/cleaned_dataset.csv")
MODEL_PATH = Path("models/saved_model/statistical_model.pkl")

# Load dataset and trained model
df = pd.read_csv(DATASET_PATH)
model = joblib.load(MODEL_PATH)

# Validate required columns
required = {"text", "base_class"}

if not required.issubset(df.columns):
    raise ValueError("Required dataset columns are missing.")

df = df.dropna(subset=["text", "base_class"])

X = df["text"].astype(str)
y = df["base_class"].astype(str)

# Recreate the original training split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Predict using the saved model
predictions = model.predict(X_test)

print("\n========== STATISTICAL ML EVALUATION ==========")

print("\nTest samples:", len(X_test))

print("\nModel classes:")
print(model.classes_ if hasattr(model, "classes_")
      else model.named_steps[list(model.named_steps)[-1]].classes_)

print("\nAccuracy:")
print(round(accuracy_score(y_test, predictions), 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=model.classes_
    if hasattr(model, "classes_")
    else model.named_steps[list(model.named_steps)[-1]].classes_
))

print("\n========== EVALUATION COMPLETE ==========")
