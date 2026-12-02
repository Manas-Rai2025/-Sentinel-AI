
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from pathlib import Path

DATASET = Path("data/security_benchmark.csv")
MODEL = Path("models/saved_model/statistical_model.pkl")

df = pd.read_csv(DATASET)
model = joblib.load(MODEL)

# Inspect model classes
if hasattr(model, "classes_"):
    classes = model.classes_
else:
    final_model = list(model.named_steps.values())[-1]
    classes = final_model.classes_

print("Model classes:", classes)

# Do not assume the dataset's five original classes
# have a BENIGN/MALICIOUS meaning.
# This benchmark has explicitly verified binary labels.

# Map only if the model's class labels are verified.
# Update this mapping after inspecting the original labels.
CLASS_MAPPING = {
    "BENIGN": "BENIGN",
    "MALICIOUS": "MALICIOUS"
}

if not set(CLASS_MAPPING).issubset(set(classes)):
    raise ValueError(
        "The trained model does not have the required "
        "BENIGN and MALICIOUS classes. Do not guess "
        "the mapping. Inspect the original dataset labels."
    )

predictions = model.predict(df["text"].astype(str))

actual = df["label"].str.upper().tolist()
predicted = [str(p).upper() for p in predictions]

print("\n========== STATISTICAL ML EVALUATION ==========")

print("Accuracy:", accuracy_score(actual, predicted))

print("Precision:", precision_score(
    actual, predicted,
    pos_label="MALICIOUS",
    zero_division=0
))

print("Recall:", recall_score(
    actual, predicted,
    pos_label="MALICIOUS",
    zero_division=0
))

print("F1 Score:", f1_score(
    actual, predicted,
    pos_label="MALICIOUS",
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    actual,
    predicted,
    labels=["BENIGN", "MALICIOUS"]
))

print("\nClassification Report:")
print(classification_report(
    actual,
    predicted,
    labels=["BENIGN", "MALICIOUS"],
    zero_division=0
))
