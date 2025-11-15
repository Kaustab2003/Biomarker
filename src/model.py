from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
import joblib
from config import RANDOM_STATE

def train_model(df, output_path, target_column):
    print("➡ Training Random Forest Model...")
    os.makedirs(output_path, exist_ok=True)
    
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset. Available columns: {list(df.columns)}")
    target = target_column
    X = df.drop(target, axis=1)
    y = df[target]
    
    # Drop non-informative identifier if present
    if 'patient_id' in X.columns:
        X = X.drop(columns=['patient_id'])

    # Encode categorical features
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    if categorical_cols:
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

    # Show dataset info
    print(f"Features: {list(X.columns)}")
    print(f"Target: {target}")
    print(f"Classes: {y.unique()}")
    print("Class distribution:")
    print(y.value_counts())
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    
    # Train model
    class_counts = y.value_counts(normalize=True)
    minority_share = class_counts.min()
    class_weight = 'balanced' if minority_share < 0.35 else None
    if class_weight:
        print("Using class_weight='balanced' due to class imbalance.")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        max_depth=10,
        min_samples_split=5,
        class_weight=class_weight
    )
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    # Calculate metrics
    acc = accuracy_score(y_test, y_pred)
    
    print(f"✔ Model Accuracy: {acc*100:.2f}%")
    
    # 1. Feature Importance Plot
    importance = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(data=feature_importance_df, x='importance', y='feature')
    plt.title("Feature Importance")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(output_path + "feature_importance.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=model.classes_, yticklabels=model.classes_)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_path + "confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Save detailed report
    with open(output_path + "report.txt", "w") as f:
        f.write("=" * 50 + "\n")
        f.write("BIOMARKER HEALTH CLASSIFICATION REPORT\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Model Accuracy: {acc*100:.2f}%\n\n")
        
        f.write("Dataset Information:\n")
        f.write(f"- Total samples: {len(df)}\n")
        f.write(f"- Features: {len(X.columns)}\n")
        f.write(f"- Classes: {len(y.unique())}\n")
        f.write(f"- Training samples: {len(X_train)}\n")
        f.write(f"- Test samples: {len(X_test)}\n\n")
        
        f.write("Feature Importance (Top 10):\n")
        for _, row in feature_importance_df.head(10).iterrows():
            f.write(f"- {row['feature']}: {row['importance']:.4f}\n")
        f.write("\n")
        
        f.write("Classification Report:\n")
        f.write(classification_report(y_test, y_pred))
        
        f.write("\nModel Parameters:\n")
        f.write(f"- n_estimators: 100\n")
        f.write(f"- max_depth: 10\n")
        f.write(f"- random_state: 42\n")
    
    # 4. Save feature importance CSV
    feature_importance_df.to_csv(output_path + "feature_importance.csv", index=False)
    
    print("✔ Classification report saved!")
    print("✔ Feature importance saved!")
    print("✔ Confusion matrix saved!")
    
    joblib.dump(model, os.path.join(output_path, "model.pkl"))
    print("✔ Trained model saved as model.pkl!")
    
    return model, feature_importance_df
