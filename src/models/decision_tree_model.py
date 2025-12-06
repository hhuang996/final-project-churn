from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score


def train_decision_tree(X_train, y_train, X_val, y_val):
    max_depth_list = [3, 5, 7, 9, None]
    min_leaf_list = [1, 5, 10, 20]

    best_auc = -1
    best_params = None
    best_model = None

    for depth in max_depth_list:
        for leaf in min_leaf_list:
            model = DecisionTreeClassifier(
                max_depth=depth,
                min_samples_leaf=leaf,
                random_state=58,
            )
            model.fit(X_train, y_train)

            val_proba = model.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, val_proba)

            if auc > best_auc:
                best_auc = auc
                best_params = (depth, leaf)
                best_model = model

    print(f"[Decision Tree] Best params = depth={best_params[0]}, leaf={best_params[1]}, AUC={best_auc:.4f}")
    return best_model
