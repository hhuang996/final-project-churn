from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


def train_knn_model(X_train, y_train, X_val, y_val):
    best_auc = -1
    best_k = None
    best_model = None

    for k in [3, 5, 7, 11, 15, 21]:
        pipe = make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=k),
        )
        pipe.fit(X_train, y_train)

        val_proba = pipe.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, val_proba)

        if auc > best_auc:
            best_auc = auc
            best_k = k
            best_model = pipe

    print(f"[k-NN] Best k = {best_k} with AUC = {best_auc:.4f}")
    return best_model
