from sklearn.model_selection import train_test_split
import pandas as pd


DROP_COLS = [
    "Churn",
    "CustomerID",
    "Customer Status",
    "Gender_Encoded",
    "Status_Encoded",
]


def split_data(df: pd.DataFrame):
    """
    Split cleaned dataset into training, validation, and test sets.
    Also handles one-hot encoding ensuring consistent columns.
    """

    df = df.copy()

    y = df["Churn"]

    X = df.drop(columns=DROP_COLS, errors="ignore")

    # One-hot encode all categoricals
    X = pd.get_dummies(X, drop_first=True)

    # First, split train/test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=58, stratify=y
    )

    # Then split train/val
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=58, stratify=y_train_val
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
