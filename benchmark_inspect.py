
import pandas as pd

path = "data/security_benchmark.csv"

df = pd.read_csv(path)

print("Benchmark Dataset Shape:", df.shape)

print("\nLabel Distribution:")
print(df["label"].value_counts())

print("\nDataset Preview:")
print(df.head(10).to_string(index=False))

assert set(df["label"].unique()) == {"BENIGN", "MALICIOUS"}

print("\nBenchmark dataset validation successful!")

