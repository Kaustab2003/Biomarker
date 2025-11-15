import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import os

def run_eda(df, output_path, target_column):
    print("➡ Running Exploratory Data Analysis...")
    
    # Ensure output directory exists
    os.makedirs(output_path, exist_ok=True)
    
    # 1. Correlation Heatmap
    plt.figure(figsize=(12, 8))
    numeric_df = df.select_dtypes(include=['number'])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', center=0, 
                square=True, fmt='.2f')
    plt.title("Correlation Heatmap of Biomarkers")
    plt.tight_layout()
    plt.savefig(output_path + "heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Distribution plots for each biomarker
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset. Available columns: {list(df.columns)}")
    target = target_column
    
    for col in df.columns[:-1]:
        if df[col].dtype in ['int64', 'float64']:
            # Distribution plot
            plt.figure(figsize=(10, 6))
            sns.histplot(data=df, x=col, hue=target, multiple="stack", kde=True)
            plt.title(f"Distribution of {col} by Health Group")
            plt.xlabel(col)
            plt.ylabel("Count")
            plt.tight_layout()
            plt.savefig(output_path + f"distribution_{col}.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            # Boxplot by health group
            plt.figure(figsize=(10, 6))
            sns.boxplot(x=target, y=col, data=df)
            plt.title(f"{col} by Health Group")
            plt.xlabel("Health Group")
            plt.ylabel(col)
            plt.tight_layout()
            plt.savefig(output_path + f"boxplot_{col}.png", dpi=300, bbox_inches='tight')
            plt.close()
    
    # 3. Pair plot for up to 5 numeric biomarkers (excluding target)
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    if target in numeric_cols:
        numeric_cols.remove(target)
    if len(numeric_cols) > 5:
        numeric_cols = numeric_cols[:5]

    if len(numeric_cols) > 1:
        pair_df = df[numeric_cols + [target]]
        g = sns.pairplot(pair_df, hue=target, diag_kind='hist')
        g.fig.suptitle("Pair Plot of Biomarkers", y=1.02)
        g.fig.savefig(output_path + "pairplot.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    # 4. Target distribution
    plt.figure(figsize=(8, 6))
    df[target].value_counts().plot(kind='bar')
    plt.title("Distribution of Health Groups")
    plt.xlabel("Health Group")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_path + "target_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✔ EDA completed! All charts saved in output folder.")
    print(f"Generated {len(df.columns[:-1])*2 + 3} visualization files")
