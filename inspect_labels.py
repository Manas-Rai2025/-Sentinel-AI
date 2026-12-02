
import pandas as pd
import joblib
from pathlib import Path

dataset_path = Path("data/processed/cleaned_dataset.csv")
model_path = Path("models/saved_model/statistical_model.pkl")

# Inspect dataset
df = pd.read_csv(dataset_path)

print("\n========== DATASET LABELS ==========")

print("\nClass distribution:")
print(df["base_class"].value_counts(dropna=False))

print("\nExamples from every class:")

for label, group in df.groupby("base_class"):
    print("\nCLASS:", label)
    print("Number of samples:", len(group))

    for text in group["text"].dropna().head(5):
        print(" -", text)

# Inspect trained model
model = joblib.load(model_path)

print("\n========== MODEL CLASSES ==========")

if hasattr(model, "classes_"):
    print(model.classes_)
else:
    final_model = list(model.named_steps.values())[-1]
    print(final_model.classes_)

print("\n========== INSPECTION COMPLETE ==========")
