import argparse
import os
import sys
import pandas as pd
import joblib

import config


def preprocess_features(df: pd.DataFrame, target_column: str = None):
    # Preserve an identifier if present
    id_col = df["patient_id"] if "patient_id" in df.columns else None

    # Drop target column if present
    if target_column and target_column in df.columns:
        df = df.drop(columns=[target_column])

    # Drop non-informative identifier from features
    if "patient_id" in df.columns:
        df = df.drop(columns=["patient_id"])

    # Encode categorical features consistently with training
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if categorical_cols:
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    return df, id_col


def align_features(X: pd.DataFrame, feature_names_in):
    # Ensure all expected features exist; add missing ones as zeros
    for col in feature_names_in:
        if col not in X.columns:
            X[col] = 0

    # Drop any extra columns not seen during training
    X = X[[col for col in feature_names_in]]
    return X


def main():
    parser = argparse.ArgumentParser(description="Predict health group from biomarker CSV using a trained model.")
    parser.add_argument("--model-path", type=str, default=os.path.join("output", "model.pkl"), help="Path to trained model .pkl")
    parser.add_argument("--input-csv", type=str, required=True, help="Path to input CSV for prediction")
    parser.add_argument("--output-path", type=str, default=config.OUTPUT_PATH, help="Directory to write predictions.csv")
    parser.add_argument("--target-column", type=str, default=getattr(config, "TARGET_COLUMN", None), help="Target column to drop if present")
    args = parser.parse_args()

    model_path = args.model_path
    input_csv = args.input_csv
    output_path = args.output_path
    target_column = args.target_column

    try:
        os.makedirs(output_path, exist_ok=True)

        print("➡ Loading trained model...")
        model = joblib.load(model_path)
        feature_names_in = getattr(model, "feature_names_in_", None)
        if feature_names_in is None:
            raise RuntimeError("Model is missing feature_names_in_. Ensure it was trained with scikit-learn >= 1.0.")

        print("➡ Loading input CSV...")
        df = pd.read_csv(input_csv)
        print(f"Input shape: {df.shape}")

        print("➡ Preprocessing features...")
        X, id_col = preprocess_features(df, target_column)
        X = align_features(X, feature_names_in)

        print("➡ Running predictions...")
        preds = model.predict(X)
        proba = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)
            classes = list(model.classes_)
        else:
            classes = []

        print("➡ Saving predictions...")
        out_df = pd.DataFrame({"predicted_label": preds})
        if id_col is not None:
            out_df.insert(0, "patient_id", id_col.values)

        if proba is not None:
            # Add probability columns per class
            for i, cls in enumerate(classes):
                out_df[f"proba_{cls}"] = proba[:, i]

        out_file = os.path.join(output_path, "predictions.csv")
        out_df.to_csv(out_file, index=False)
        print(f"✔ Predictions saved to {out_file}")

    except Exception as e:
        print(f"\n❌ ERROR during prediction: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()