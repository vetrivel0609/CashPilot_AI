from pathlib import Path
import pandas as pd

data_dir = Path(__file__).resolve().parent.parent / "data"
csv_files = sorted(data_dir.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(f"No CSV files found in: {data_dir}")

for csv_file in csv_files:
    df = pd.read_csv(csv_file)

    print(f"\n{csv_file.name}: {len(df)} rows, {len(df.columns)} columns")
    print("Columns:", ", ".join(df.columns))

    missing = df.isna().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        print("Missing values:")
        print(missing.to_string())