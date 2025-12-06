import numpy as np


class BaselineChurnModel:
    """
    Weighted hand-crafted baseline model based on your notebook.
    """

    def __init__(self):
        self.weights = {
            "Inactive": 100,
            "Monthly": 90,
            "HighCalls": 60,
            "LowSpend": 50,
            "Female": 35,
            "LongInactive": 40,
            "Older": 25,
        }
        self.total = sum(self.weights.values())

    def predict_proba(self, X):
        X = X.copy()

        X["Inactive"] = (X["Customer Status_inactive"] == 1).astype(int) if "Customer Status_inactive" in X else 0
        X["Monthly"] = (X["Contract Length_Monthly"] == 1).astype(int) if "Contract Length_Monthly" in X else 0
        X["HighCalls"] = (X["Support Calls"] >= 3).astype(int)
        X["LowSpend"] = (X["Total Spend"] < 600).astype(int)
        X["Female"] = (X["Gender_Female"] == 1).astype(int) if "Gender_Female" in X else 0
        X["LongInactive"] = (X["Last Interaction"] > 17).astype(int)
        X["Older"] = (X["Age"] > 40).astype(int)

        score = sum(self.weights[k] * X[k] for k in self.weights)
        prob1 = score / self.total
        prob0 = 1 - prob1

        return np.vstack([prob0, prob1]).T

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def train_baseline_model(X_train, y_train):
    """Baseline model does not require fitting."""
    return BaselineChurnModel()
