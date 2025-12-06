import matplotlib.pyplot as plt
import seaborn as sns


def plot_eda(df):
    """Produce simple EDA plots (top correlations, churn distribution)."""

    plt.figure(figsize=(5, 4))
    sns.countplot(x=df["Churn"])
    plt.title("Churn Distribution")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()
