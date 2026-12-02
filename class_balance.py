
import pandas as pd

df = pd.read_csv("data/processed/cleaned_dataset.csv")

print("\n========== CLASS BALANCE ANALYSIS ==========")

counts = df["base_class"].value_counts()

for label, count in counts.items():
    percentage = count / len(df) * 100

    print(
        f"{label:25} "
        f"Samples: {count:5} "
        f"Percentage: {percentage:.2f}%"
    )

print("\nTotal samples:", len(df))

print("\nMinimum class size:", counts.min())
print("Maximum class size:", counts.max())

print("\nClass imbalance ratio:",
      round(counts.max() / counts.min(), 2))

print("\n========== ANALYSIS COMPLETE ==========")
