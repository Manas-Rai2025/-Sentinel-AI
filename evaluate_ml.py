
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATASET = Path("data/processed/cleaned_dataset.csv")
MODEL = Path("models/saved_model/statistical_model.pkl")

df = pd.read_csv(DATASET)
model = joblib.load(MODEL)

print("\n========== DATASET VALIDATION ==========")
print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["base_class"].value_counts())

print("\n========== MODEL CLASSES ==========")
if hasattr(model, "classes_"):
    print(model.classes_)
else:
    print(model.named_steps[list(model.named_steps)[-1]].classes_)

print("\n========== DATASET LABEL INSPECTION ==========")
for label, group in df.groupby("base_class"):
    print("\nLABEL:", label)
    for text in group["text"].dropna().head(3):
        print("-", text)

print("\n========== MODEL EVALUATION ==========")

print("This script inspects the model and dataset.")
print("A valid independent evaluation requires verified")
print("BENIGN/MALICIOUS labels and an untouched test set.")

print("\n========== INSPECTION COMPLETE ==========")
