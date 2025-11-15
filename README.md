# 🔬 Biomarker Analysis & Health Group Classification

An end-to-end machine learning project that cleans and analyzes biomarker data, trains a classifier to predict recent hospital visits, and generates comprehensive visualizations, reports, a saved model, and standalone predictions.

## Overview

- Loads biomarker CSV data and performs cleaning (duplicates, missing values).
- Runs EDA to visualize correlations, distributions, boxplots, pair plots, and target balance.
- Trains a Random Forest classifier with stratified split and optional class weights for imbalance.
- Saves plots, a detailed text report, feature importance CSV, and the trained model (`model.pkl`).
- Provides a `predict.py` script to load the saved model and generate predictions for any compatible CSV.
- Includes basic unit tests for data loading and cleaning.

## Project Structure

```
biomarker-project/
│── data/
│   └── patient_lab_results.csv      # Your dataset
│
│── src/
│   ├── config.py                    # Configuration constants
│   ├── load_data.py                 # Data loading with error handling
│   ├── clean_data.py                # Data cleaning utilities
│   ├── eda.py                       # Exploratory data analysis visuals
│   ├── model.py                     # Model training, metrics, and saving
│   ├── main.py                      # Pipeline orchestrator with CLI overrides
│   └── predict.py                   # Standalone predictions from CSV
│
│── output/
│   ├── heatmap.png                  # Correlation heatmap
│   ├── distribution_*.png           # Biomarker distributions
│   ├── boxplot_*.png                # Boxplots by health group
│   ├── pairplot.png                 # Biomarker relationships
│   ├── target_distribution.png      # Class balance
│   ├── feature_importance.png       # Feature importance chart
│   ├── feature_importance.csv       # Feature importance data
│   ├── confusion_matrix.png         # Model performance
│   ├── model.pkl                    # Saved trained model
│   ├── report.txt                   # Detailed analysis report
│   └── predictions.csv              # Predictions from predict.py (optional)
│
└── requirements.txt                 # Python dependencies
```

## How It Works (Pipeline)

1. Load: Read CSV into a DataFrame with informative logging.
2. Clean: Drop duplicates and fill missing numeric values with column means.
3. EDA: Generate multiple plots and save them to `output/`.
4. Train: Prepare features (encode categoricals, drop `patient_id`), split data, train Random Forest, compute metrics.
5. Report: Save plots, feature importance CSV, and a detailed text report.
6. Save Model: Serialize the trained model to `output/model.pkl`.
7. Predict: Use `src/predict.py` to load `model.pkl` and predict on new CSVs.

## Modules & Key Functions

- `src/config.py`
  - `DATA_PATH`: default path to the input CSV (e.g., `data/patient_lab_results.csv`).
  - `OUTPUT_PATH`: directory for all outputs (e.g., `output/`).
  - `TARGET_COLUMN`: name of the label column (e.g., `recent_hospital_visit`).
  - `RANDOM_STATE`: seed for reproducibility.

- `src/load_data.py`
  - `load_dataset(path) -> pd.DataFrame`: reads CSV, prints shape/columns, returns DataFrame; handles `FileNotFoundError` and other exceptions.

- `src/clean_data.py`
  - `clean_dataset(df) -> pd.DataFrame`: logs initial stats, removes duplicates, fills numeric NaNs with column means, prints final stats.

- `src/eda.py`
  - `run_eda(df, output_path, target_column)`: ensures output directory; generates correlation heatmap; for each numeric biomarker, saves distribution and boxplot by `target_column`; creates pair plot (up to 5 numeric features) and target distribution chart.

- `src/model.py`
  - `train_model(df, output_path, target_column) -> (model, feature_importance_df)`: ensures output directory; drops `patient_id` if present; one-hot encodes categorical features (`pd.get_dummies(drop_first=True)`); stratified train/test split; detects imbalance and applies `class_weight='balanced'` (if minority share < 0.35); trains `RandomForestClassifier` (100 estimators, max_depth=10, min_samples_split=5); saves feature importance chart/CSV, confusion matrix, and a detailed `report.txt`; serializes the model to `output/model.pkl`.

- `src/main.py`
  - Orchestrates the entire pipeline with CLI overrides.
  - CLI flags: `--data-path`, `--target-column`, `--output-path` (default values from `src/config.py`).
  - Prints a summary of generated files on success.

- `src/predict.py`
  - Loads `output/model.pkl` and the input CSV, preprocesses features consistently (drops target if present, drops `patient_id` from features; one-hot encodes categoricals), aligns DataFrame columns to `model.feature_names_in_`, and writes `output/predictions.csv` including probabilities when available.
  - CLI flags: `--model-path`, `--input-csv` (required), `--output-path`, `--target-column`.

- `tests/test_load_clean.py`
  - `unittest` cases for data loading and cleaning: ensures the dataset loads and cleaning removes duplicates and fills numeric NaNs.

## Installation

```bash
pip install -r requirements.txt
```

Python 3.8+ recommended. Dependencies: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib` (for model saving), and `unittest` (stdlib) for tests.

## Usage

### Quick Start

```bash
python src/main.py
```

### CLI Overrides

```bash
python src/main.py \
  --data-path data/patient_lab_results.csv \
  --target-column recent_hospital_visit \
  --output-path output/
```

### Predict on a CSV

```bash
python src/predict.py \
  --model-path output/model.pkl \
  --input-csv data/patient_lab_results.csv \
  --output-path output/ \
  --target-column recent_hospital_visit
```

This generates `output/predictions.csv` with columns: `patient_id` (if present), `predicted_label`, and per-class probability columns (e.g., `proba_No`, `proba_Yes`).

## Outputs

- Visuals: `heatmap.png`, `distribution_*.png`, `boxplot_*.png`, `pairplot.png`, `target_distribution.png`.
- Model: `model.pkl` (saved trained random forest).
- Metrics: `confusion_matrix.png`, `feature_importance.png`, `feature_importance.csv`, `report.txt` (accuracy, classification report, dataset/mode details).
- Predictions: `predictions.csv` generated by `predict.py`.

## Data & Assumptions

- Expected columns include numeric biomarkers and categorical `ekg_result`.
- `TARGET_COLUMN` is a binary label (`recent_hospital_visit` with values like `Yes`/`No`).
- `patient_id` is treated as an identifier (excluded from features but preserved in predictions output).

## Tools & Libraries Used

- `pandas` / `numpy`: data handling and numeric operations.
- `seaborn` / `matplotlib`: visualizations for EDA.
- `scikit-learn`: train/test split, RandomForestClassifier, metrics, and model attributes.
- `joblib`: model serialization to `.pkl`.
- `unittest`: basic unit testing framework.

## Testing

Run unit tests:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

## Configuration

- Edit `src/config.py`:
  - `DATA_PATH`: input CSV location.
  - `OUTPUT_PATH`: directory to save all outputs.
  - `TARGET_COLUMN`: label column name.
  - `RANDOM_STATE`: seed for reproducibility.
- Or override these via CLI flags in `src/main.py` and `src/predict.py`.

## Class Imbalance Handling

- The pipeline checks class distribution and automatically sets `class_weight='balanced'` when the minority class share is below 35% to mitigate imbalance.
- Train/test split is stratified by the target label.

## Troubleshooting

- "could not convert string to float": Ensure categorical columns (like `ekg_result`) are correctly encoded; the pipeline uses `pd.get_dummies(drop_first=True)` automatically.
- "Target column not found": Confirm `TARGET_COLUMN` in `src/config.py` or pass `--target-column` via CLI.
- Missing outputs: Verify write permissions to `OUTPUT_PATH` and that the directory exists (the pipeline creates it if missing).

## Future Improvements

- Add cross-validation and hyperparameter tuning (GridSearch/RandomizedSearch).
- Export a confusion matrix and classification report as JSON for programmatic use.
- Add more tests for EDA and model training, and optional logging configuration.

---

🎉 Your biomarker analysis project is ready to run, reproduce, and predict!