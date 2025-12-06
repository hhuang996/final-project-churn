import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score


def plot_confusion_matrices(y_true, preds_dict):
    """Plot confusion matrices for multiple models."""
    n = len(preds_dict)
    cols = 3
    rows = (n + cols - 1) // cols

    plt.figure(figsize=(6 * cols, 4 * rows))

    for i, (name, preds) in enumerate(preds_dict.items(), 1):
        cm = confusion_matrix(y_true, preds)
        plt.subplot(rows, cols, i)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(name)
        plt.xlabel("Predicted")
        plt.ylabel("Actual")

    plt.tight_layout()
    plt.show()


def plot_performance_comparison(metrics_dict):
    """Plot bar chart comparing model metrics."""
    import pandas as pd

    df = pd.DataFrame(metrics_dict).T  # rows = models
    df.plot(kind="bar", figsize=(10, 6))
    plt.title("Model Performance Comparison")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()


def plot_roc_curves(y_true, proba_dict):
    """Plot ROC curves for multiple models."""
    plt.figure(figsize=(7, 6))

    for name, proba in proba_dict.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", linewidth=2)

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
