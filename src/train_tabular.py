# src/train_tabular.py
import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
from data_prep import load_tabular, preprocess_tabular_train

def train(csv_path="data/pneumonia_tabular.csv", out_path="models/tabular_model.pkl"):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    X, y = load_tabular(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # preprocess (scale + encode)
    X_train_proc, X_test_proc, scaler = preprocess_tabular_train(X_train, X_test)

    # RandomForest
    rf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', n_jobs=-1)
    rf.fit(X_train_proc, y_train)
    rf_pred = rf.predict(X_test_proc)
    rf_proba = rf.predict_proba(X_test_proc)[:, 1]
    print("RandomForest:")
    print(classification_report(y_test, rf_pred))
    print("Confusion matrix:\n", confusion_matrix(y_test, rf_pred))
    try:
        print("ROC AUC:", roc_auc_score(y_test, rf_proba))
    except:
        pass
    rf_acc = accuracy_score(y_test, rf_pred)

    # XGBoost
    xgb = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5,
                        use_label_encoder=False, eval_metric="logloss", random_state=42, n_jobs=-1)
    xgb.fit(X_train_proc, y_train)
    xgb_pred = xgb.predict(X_test_proc)
    xgb_proba = xgb.predict_proba(X_test_proc)[:, 1]
    print("\nXGBoost:")
    print(classification_report(y_test, xgb_pred))
    print("Confusion matrix:\n", confusion_matrix(y_test, xgb_pred))
    try:
        print("ROC AUC:", roc_auc_score(y_test, xgb_proba))
    except:
        pass
    xgb_acc = accuracy_score(y_test, xgb_pred)

    # choose best
    best_model = xgb if xgb_acc >= rf_acc else rf
    chosen = "XGBoost" if best_model is xgb else "RandomForest"
    print(f"\nSelected best model: {chosen} (acc: {max(rf_acc, xgb_acc):.4f})")

    # Save pipeline pieces in a dict: model + scaler + feature columns
    joblib.dump({
        "model": best_model,
        "scaler": scaler,
        "feature_columns": X_train_proc.columns.tolist()
    }, out_path)
    print("Saved tabular model to", out_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/pneumonia_tabular.csv")
    parser.add_argument("--out", default="models/tabular_model.pkl")
    args = parser.parse_args()
    train(csv_path=args.csv, out_path=args.out)
