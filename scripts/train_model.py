import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def load_data(csv_path: Path):
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Drop rows where target definitions might be fully null
    df = df.dropna(subset=['output_fault_status'])
    return df

def feature_selection_and_plotting(X, y, output_dir: Path, title: str):
    print(f"Running Random Forest Feature Importance for: {title}")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    top_n = 20
    top_indices = indices[:top_n]
    
    plt.figure(figsize=(10, 8))
    sns.barplot(x=importances[top_indices], y=X.columns[top_indices], palette='viridis', hue=X.columns[top_indices])
    plt.title(f"Top {top_n} Feature Importances - {title}")
    plt.xlabel("Relative Importance")
    plt.ylabel("Features")
    plt.tight_layout()
    plt.savefig(output_dir / f"feature_importance_{title.replace(' ', '_')}.png", dpi=150)
    plt.close()

def evaluate_models(X_train, X_test, y_train, y_test, output_dir: Path, task_name: str, labels=None) -> dict:
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "SVM (SVC)": SVC(kernel='rbf', probability=True, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"[{task_name}] Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, labels=labels, zero_division=0)
        
        print(f"Accuracy ({name}): {acc:.4f}\n")
        
        # Plot Confusion Matrix
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        plt.figure(figsize=(10, 8))
        if labels is None:
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        else:
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
        plt.title(f"Confusion Matrix: {name}\nTask: {task_name}")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        plt.savefig(output_dir / f"cm_{task_name.replace(' ', '_')}_{name.replace(' ', '_')}.png", dpi=150)
        plt.close()
        
        results[name] = {
            "accuracy": float(acc),
            "report": report
        }
    return results

def main():
    parser = argparse.ArgumentParser(description="Baseline ML Training Script for CWRU Project")
    parser.add_argument("--input", type=Path, required=True, help="Path to combined_features_with_outputs.csv")
    parser.add_argument("--output", type=Path, required=True, help="Path to output dir for models and plots")
    args = parser.parse_args()
    
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load Data
    df = load_data(args.input)
    
    # 2. Extract feature columns (td_, fd_, tf_)
    feature_cols = [c for c in df.columns if c.startswith('td_') or c.startswith('fd_') or c.startswith('tf_')]
    
    # Preprocessing numerical features
    # Some tf_ features for plotting/series paths shouldn't be here, filter them out!
    feature_cols = [c for c in feature_cols if not c.endswith("_path")]
    X_full = df[feature_cols].copy()
    
    # Handle any NaNs globally (impute with median)
    X_full = X_full.fillna(X_full.median())
    
    print(f"Total structured features used: {len(feature_cols)}")
    
    # ---------------------------------------------------------
    # TASK 1: BINARY FAULT DETECTION (FAULT vs NO_FAULT)
    # ---------------------------------------------------------
    print("\n" + "="*50)
    print("TASK 1: Binary Fault Detection")
    print("="*50)
    
    y_detect = df['output_fault_status'].fillna('UNKNOWN')
    
    # Remove 'UNKNOWN' class if exists (optional but recommended)
    mask_detect = y_detect.isin(["FAULT", "NO_FAULT"])
    X_detect = X_full[mask_detect]
    y_detect = y_detect[mask_detect]

    # Feature Importance for Detection
    feature_selection_and_plotting(X_detect, y_detect, output_dir, "Binary_Detection")
    
    # Split & Scale - FIXED DATA LEAKAGE USING GROUP SHUFFLE SPLIT
    groups_detect = df.loc[mask_detect, 'source_basename']
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X_detect, y_detect, groups=groups_detect))
    
    X_train_d = X_detect.iloc[train_idx]
    X_test_d = X_detect.iloc[test_idx]
    y_train_d = y_detect.iloc[train_idx]
    y_test_d = y_detect.iloc[test_idx]
    scaler_d = StandardScaler()
    X_train_d_scaled = scaler_d.fit_transform(X_train_d)
    X_test_d_scaled = scaler_d.transform(X_test_d)
    
    labels_detect = sorted(y_detect.unique())
    results_detect = evaluate_models(X_train_d_scaled, X_test_d_scaled, y_train_d, y_test_d, output_dir, "Binary_Detection", labels=labels_detect)
    
    
    # ---------------------------------------------------------
    # TASK 2: MULTI-CLASS FAULT DIAGNOSIS (Fault Location + Diameter)
    # ---------------------------------------------------------
    print("\n" + "="*50)
    print("TASK 2: Multi-class Fault Diagnosis")
    print("="*50)
    
    # Filter dataset to only FAULT rows
    df_fault = df[df['output_fault_status'] == 'FAULT'].copy()
    X_diag_full = df_fault[feature_cols].copy()
    X_diag_full = X_diag_full.fillna(X_diag_full.median())
    
    # Compound target
    df_fault['compound_target'] = df_fault['output_fault_location'].astype(str) + "_" + df_fault['output_fault_diameter_in'].astype(str)
    y_diag = df_fault['compound_target']
    
    # Feature Importance for Diagnosis
    feature_selection_and_plotting(X_diag_full, y_diag, output_dir, "Multi_Diagnosis")
    
    # Split using GroupShuffleSplit to prevent segment data leakage
    groups_diag = df_fault['source_basename']
    gss_diag = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss_diag.split(X_diag_full, y_diag, groups=groups_diag))
    X_train_diag = X_diag_full.iloc[train_idx]
    X_test_diag = X_diag_full.iloc[test_idx]
    y_train_diag = y_diag.iloc[train_idx]
    y_test_diag = y_diag.iloc[test_idx]

    scaler_diag = StandardScaler()
    X_train_diag_scaled = scaler_diag.fit_transform(X_train_diag)
    X_test_diag_scaled = scaler_diag.transform(X_test_diag)
    
    labels_diag = sorted(y_diag.unique())
    results_diag = evaluate_models(X_train_diag_scaled, X_test_diag_scaled, y_train_diag, y_test_diag, output_dir, "Multi_Diagnosis", labels=labels_diag)
    
    # Summarize Results
    final_output = {
        "Binary_Detection": results_detect,
        "Multi_Diagnosis": results_diag
    }
    
    with open(output_dir / "ml_reports.json", "w") as f:
        json.dump(final_output, f, indent=4)
        
    print(f"\nAll models trained successfully. Artifacts saved to: {output_dir}")

if __name__ == "__main__":
    main()
