
import pandas as pd
from pathlib import Path

DATASET_PATH = Path("data/processed/cleaned_dataset.csv")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

print("\n" + "=" * 65)
print("       SENTINEL AI - DATASET CLASS ANALYSIS")
print("=" * 65)

# 1. Dataset information
print("\n1. DATASET INFORMATION")

print("Total rows:", len(df))
print("Total columns:", len(df.columns))
print("Columns:", df.columns.tolist())

# 2. Class distribution
print("\n2. CLASS DISTRIBUTION")

class_counts = df["base_class"].value_counts(dropna=False)

for label, count in class_counts.items():

    percentage = (count / len(df)) * 100

    print(
        f"{str(label):25} "
        f"Count: {count:6} "
        f"Percentage: {percentage:.2f}%"
    )

# 3. Inspect examples
print("\n3. EXAMPLES FROM EACH CLASS")

for label in sorted(df["base_class"].dropna().unique()):

    group = df[df["base_class"] == label]

    print("\n" + "-" * 65)
    print("CLASS:", label)
    print("TOTAL SAMPLES:", len(group))
    print("-" * 65)

    for index, text in enumerate(
        group["text"].dropna().head(10),
        start=1
    ):

        print(f"\nExample {index}:")
        print(str(text)[:600])

# 4. Missing and duplicate data
print("\n4. DATA QUALITY")

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate text rows:")
print(df["text"].duplicated().sum())

# 5. Final summary
print("\n5. MODEL CLASS NAMES")

for label in sorted(df["base_class"].dropna().unique()):
    print("-", label)

print("\n" + "=" * 65)
print("       DATASET ANALYSIS COMPLETED")
print("=" * 65)
