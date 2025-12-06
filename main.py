from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from src.data.load_data import load_dataset          
from src.data.preprocess import clean_dataset        
from src.data.split_data import split_data           

from src.models.baseline_model import train_baseline_model       
from src.models.knn_model import train_knn_model                 
from src.models.decision_tree_model import train_decision_tree   

from src.visualization.eda import plot_eda                       
from src.visualization.performance import (
    plot_confusion_matrices,    
    plot_performance_comparison, 
    plot_roc_curves,            
)


def main() -> None:
  
    # 1. Load raw data
    print("--- Loading data ---")
    raw_df = load_dataset("data/raw/train.csv")
    print(f"Raw dataset shape: {raw_df.shape}")

   
    # 2. Clean data
    print("--- Cleaning data ---")
    clean_df = clean_dataset(raw_df)
    print(f"Cleaned dataset shape: {clean_df.shape}")

   
    # 3. EDA (on cleaned data)
    print("--- Creating EDA visuals ---")
    plot_eda(clean_df)


    # 4. Train / Val / Test split
    print("--- Splitting data into train / val / test ---")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(clean_df)


    # 5. Train models
    print("--- Training Baseline model ---")
    baseline_model = train_baseline_model(X_train, y_train)

    print("--- Training k-NN model ---")
    knn_model = train_knn_model(X_train, y_train, X_val, y_val)

    print("--- Training Decision Tree model ---")
    dt_model = train_decision_tree(X_train, y_train, X_val, y_val)


    # 6. Evaluate on validation set
    print("--- Evaluating on validation set ---")

    # Predictions
    y_val_pred_base = baseline_model.predict(X_val)
    y_val_pred_knn = knn_model.predict(X_val)
    y_val_pred_dt = dt_model.predict(X_val)

    # Probabilities (for ROC / AUC)
    y_val_proba_base = baseline_model.predict_proba(X_val)[:, 1]
    y_val_proba_knn = knn_model.predict_proba(X_val)[:, 1]
    y_val_proba_dt = dt_model.predict_proba(X_val)[:, 1]

    # Compute metrics for each model
    def compute_metrics(name, y_true, y_pred, y_proba):
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred)
        rec = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_proba)
        print(f"\n[{name}] on validation set")
        print(f"  AUC:       {auc:.4f}")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1:        {f1:.4f}")
        return {
            "AUC": auc,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1": f1,
        }

    metrics_base = compute_metrics("Baseline", y_val, y_val_pred_base, y_val_proba_base)
    metrics_knn = compute_metrics("k-NN", y_val, y_val_pred_knn, y_val_proba_knn)
    metrics_dt = compute_metrics("Decision Tree", y_val, y_val_pred_dt, y_val_proba_dt)

    # Confusion Matrices
    preds_dict = {
        "Baseline": y_val_pred_base,
        "k-NN": y_val_pred_knn,
        "Decision Tree": y_val_pred_dt,
    }
    plot_confusion_matrices(y_val, preds_dict)

    # Performance bar chart (Accuracy/Precision/Recall/F1)
    metrics_dict = {
        "Baseline": metrics_base,
        "k-NN": metrics_knn,
        "Decision Tree": metrics_dt,
    }
    plot_performance_comparison(metrics_dict)

    # ROC curves
    proba_dict = {
        "Baseline": y_val_proba_base,
        "k-NN": y_val_proba_knn,
        "Decision Tree": y_val_proba_dt,
    }
    plot_roc_curves(y_val, proba_dict)


    # 7. Choose best model & test
    print("\n--- Selecting best model based on validation AUC ---")
    best_name = max(metrics_dict.keys(), key=lambda k: metrics_dict[k]["AUC"])
    print(f"Best model on validation set: {best_name}")

    if best_name == "Baseline":
        best_model = baseline_model
    elif best_name == "k-NN":
        best_model = knn_model
    else:
        best_model = dt_model

    print(f"--- Evaluating best model ({best_name}) on test set ---")
    y_test_pred = best_model.predict(X_test)
    y_test_proba = best_model.predict_proba(X_test)[:, 1]

    cm_test = confusion_matrix(y_test, y_test_pred)
    auc_test = roc_auc_score(y_test, y_test_proba)
    acc_test = accuracy_score(y_test, y_test_pred)
    prec_test = precision_score(y_test, y_test_pred)
    rec_test = recall_score(y_test, y_test_pred)
    f1_test = f1_score(y_test, y_test_pred)

    print(f"\n[Test set performance of {best_name}]")
    print(f"  AUC:       {auc_test:.4f}")
    print(f"  Accuracy:  {acc_test:.4f}")
    print(f"  Precision: {prec_test:.4f}")
    print(f"  Recall:    {rec_test:.4f}")
    print(f"  F1:        {f1_test:.4f}")

    # confusion matrix on test set
    plt.figure(figsize=(4, 4))
    sns.heatmap(cm_test, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{best_name} Confusion Matrix (Test Set)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    print("\nDone.")


if __name__ == "__main__":
    main()
