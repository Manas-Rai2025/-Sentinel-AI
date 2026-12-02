
import pandas as pd

df = pd.read_csv("data/processed/cleaned_dataset.csv")

print("Dataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nUnique values in each column:")
for column in df.columns:
    print(f"\n{column}:")
    print(df[column].value_counts().head(15))
