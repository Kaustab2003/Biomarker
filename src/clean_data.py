import pandas as pd

def clean_dataset(df):
    print("➡ Cleaning data...")
    
    # Show initial info
    print(f"Initial shape: {df.shape}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    
    # Remove duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    duplicates_removed = initial_rows - len(df)
    
    # Fill missing values with mean for numeric columns
    numeric_cols = df.select_dtypes(include=['number']).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    
    print(f"✔ Data cleaned successfully!")
    print(f"Removed {duplicates_removed} duplicate rows")
    print(f"Final shape: {df.shape}")
    print(f"Missing values after cleaning: {df.isnull().sum().sum()}")
    
    return df
