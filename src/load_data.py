import pandas as pd

def load_dataset(path):
    try:
        df = pd.read_csv(path)
        print("✔ Dataset Loaded Successfully!")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        return df
    except FileNotFoundError:
        print("❌ ERROR: Dataset path is incorrect.")
        print(f"Expected path: {path}")
        exit()
    except Exception as e:
        print(f"❌ ERROR loading dataset: {e}")
        exit()
