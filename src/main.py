import argparse
import config
from load_data import load_dataset
from clean_data import clean_dataset
from eda import run_eda
from model import train_model
import os
import sys

def main():
    print("\n" + "="*60)
    print("🔥 BIOMARKER HEALTH CLASSIFICATION PROJECT 🔥")
    print("="*60)

    try:
        parser = argparse.ArgumentParser(description="Biomarker analysis pipeline")
        parser.add_argument("--data-path", type=str, default=config.DATA_PATH)
        parser.add_argument("--target-column", type=str, default=getattr(config, "TARGET_COLUMN", None))
        parser.add_argument("--output-path", type=str, default=config.OUTPUT_PATH)
        args = parser.parse_args()

        data_path = args.data_path
        output_path = args.output_path
        target_column = args.target_column if args.target_column else getattr(config, "TARGET_COLUMN", None)
        if not target_column:
            raise ValueError("Target column must be provided via config.TARGET_COLUMN or --target-column")

        # Step 1: Load Dataset
        print("\n📂 STEP 1: Loading Dataset...")
        df = load_dataset(data_path)
        
        # Step 2: Clean Data
        print("\n🧹 STEP 2: Cleaning Data...")
        df = clean_dataset(df)
        
        # Step 3: Exploratory Data Analysis
        print("\n📊 STEP 3: Running Exploratory Data Analysis...")
        run_eda(df, output_path, target_column)
        
        # Step 4: Train Model
        print("\n🤖 STEP 4: Training Machine Learning Model...")
        model, feature_importance = train_model(df, output_path, target_column)
        
        print("\n" + "="*60)
        print("🎯 PROJECT COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"📁 Results saved in: {output_path}")
        print("\nGenerated Files:")
        print("- heatmap.png (correlation analysis)")
        print("- distribution_*.png (biomarker distributions)")
        print("- boxplot_*.png (biomarker comparisons)")
        print("- pairplot.png (biomarker relationships)")
        print("- target_distribution.png (class balance)")
        print("- feature_importance.png & .csv (important features)")
        print("- confusion_matrix.png (model performance)")
        print("- model.pkl (saved trained model)")
        print("- report.txt (detailed analysis report)")
        print("\n🎉 Ready to submit your biomarker analysis project!")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("Please check your dataset and try again.")
        sys.exit(1)

if __name__ == "__main__":
    main()
