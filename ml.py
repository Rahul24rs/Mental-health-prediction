import pandas as pd
import os
import json
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)
import numpy as np

CLEANED_DATA_PATH = "data/cleaned_depression_dataset.csv"
MODEL_SAVE_PATH = "models/catboost_model.cbm"
TRAINING_RESULTS_PATH = "models/training_results.json"

def train_catboost():
    df = pd.read_csv(CLEANED_DATA_PATH)

    if "Name" in df.columns:
        df = df.drop(columns=["Name"])

    y = df["Depression"].apply(lambda x: 1 if str(x).strip().lower() == "yes" else 0)
    X = df.drop(columns=["Depression"])

    cat_features = []
    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = X[col].astype(str)
            cat_features.append(col)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.1,
        cat_features=cat_features,
        verbose=False,
        random_seed=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=['Not Depressed', 'Depressed'],
        output_dict=True
    )
    conf_matrix = confusion_matrix(y_test, y_pred)

    # Cast confusion matrix elements to native Python ints
    tn, fp, fn, tp = map(int, conf_matrix.ravel())

    # Convert to int if needed
    conf_matrix_list = conf_matrix.astype(int).tolist()

    roc_auc = float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))

    feature_importances = model.get_feature_importance()
    # Convert NumPy floats to Python float
    feature_importances_list = list(map(float, feature_importances))
    feature_names = list(X.columns)

    if not os.path.exists("models"):
        os.makedirs("models")
    model.save_model(MODEL_SAVE_PATH)

    results = {
        "accuracy": float(accuracy),
        "report_dict": _convert_report_dict(report_dict),
        "conf_matrix": conf_matrix_list,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "roc_auc": roc_auc,
        "feature_importances": feature_importances_list,
        "feature_names": feature_names
    }

    # Save results to JSON
    with open(TRAINING_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results

def _convert_report_dict(report_dict):
    """
    Classification report can contain np.float64 or np.int64.
    Convert them to Python floats and ints.
    """
    converted = {}
    for label, metrics in report_dict.items():
        if isinstance(metrics, dict):
            # e.g., 'precision', 'recall', etc.
            new_metrics = {}
            for k, v in metrics.items():
                # Convert numeric np types to Python float/int
                if isinstance(v, (np.float64, float)):
                    new_metrics[k] = float(v)
                elif isinstance(v, (np.int64, int)):
                    new_metrics[k] = int(v)
                else:
                    new_metrics[k] = v
            converted[label] = new_metrics
        else:
            # e.g., 'accuracy' might appear here
            if isinstance(metrics, (np.float64, float)):
                converted[label] = float(metrics)
            elif isinstance(metrics, (np.int64, int)):
                converted[label] = int(metrics)
            else:
                converted[label] = metrics
    return converted

if __name__ == "__main__":
    metrics = train_catboost()
    print("Training completed. Saved to JSON.")
    print(metrics)
