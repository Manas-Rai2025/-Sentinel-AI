
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Find CSV files
files = list(RAW_DIR.glob("*.csv"))

if not files:
    raise FileNotFoundError("No CSV file found in data/raw")

df = pd.read_csv(files[0])

print("Original shape:", df.shape)
print("Available columns:", df.columns.tolist())

# Remove completely empty rows and duplicate rows
df = df.dropna(how="all")
df = df.drop_duplicates()

# Remove leading/trailing spaces from text columns
for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].str.strip()

print("\nCleaned shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())

# Save cleaned dataset
output_path = PROCESSED_DIR / "cleaned_dataset.csv"
df.to_csv(output_path, index=False)

print("\nCleaned dataset saved to:", output_path)
