
import pandas as pd
from pathlib import Path

folder = Path("data/raw")

files = list(folder.glob("*.csv")) + list(folder.glob("*.xlsx"))

if not files:
    print("No CSV or Excel dataset found!")
    raise SystemExit

for file in files:

    print("\nProcessing:", file.name)
    print("File size:", file.stat().st_size, "bytes")

    if file.stat().st_size == 0:
        print("ERROR: Empty file!")
        continue

    if file.suffix.lower() == ".csv":
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)

    print("\nDataset Shape:", df.shape)
    print("\nColumns:", df.columns.tolist())

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDataset Information:")
    df.info()
