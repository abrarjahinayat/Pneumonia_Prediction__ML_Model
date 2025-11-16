# src/train_tabular_standalone.py
import argparse
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score

# ---------- helper functions (standalone, no TF) ----------
def load_data(csv_path):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    expected = {"age","gender","fever","cough_duration","chest_pain","pneumonia"}
    if not expected.issubset(set(df.columns)):
        raise ValueError(f"CSV missing expected columns: {expected - set(df.columns)}")
    return df

def preprocess(X_train, X_val):
    X_train = X_train.copy()
    X_val = X_val.copy()

    # map Yes/No to 1/0 for fever and chest_pain
    for col in ["fever","chest_pain"]:
        if col in X_train.columns:
            X_train[col] = X_train[col].apply(lambda s: 1 if str(s).lower().startswith('y') else 0)
            X_val[col]   = X_val[col].apply(lambda s: 1 if str(s).lower().startswith('y') else 0)

    # gender -> gender_male binary
    if "gender" in X_train.columns:
        X_train["gender_male"] = (X_train["gender"].str.lower() == "male").astype(int)
        X_val["gender_male"]   = (X_val["gender"].str.lower() == "male").astype(int)
        X_train = X_train.drop(columns=["gender"])
        X_val   = X_val.drop(columns=["gender"])

    # scale numeric columns
    num_cols = ["age","cough_duration"]
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_val[num_cols]   = scaler.transform(X_val[num_cols])

    return X_train, X_val, scaler

# ---------- main training ----------
def train(csv_path, out_path, random_state=42):
    df = load_data(csv_path)
    X = df.drop(columns=["pneumonia"])
    y = df["pneumonia"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    X_train_proc, X_test_proc, scaler = preprocess(X_train, X_test)

    # RandomForest
    print("Training RandomForest...")
    rf = RandomForestClassifier(n_estimators=200, random_state=random_state,
                                class_weight='balanced', n_jobs=-1)
    rf.fit(X_train_proc, y_train)
    rf_pred = rf.predict(X_test_proc)
    rf_proba = rf.predict_proba(X_test_proc)[:,1]
    print("\nRandomForest results:")
    print(classification_report(y_test, rf_pred))
    print("Confusion matrix:\n", confusion_matrix(y_test, rf_pred))
    try:
        print("ROC AUC:", roc_auc_score(y_test, rf_proba))
    except Exception:
        pass
    rf_acc = accuracy_score(y_test, rf_pred)

    # XGBoost
    print("\nTraining XGBoost...")
    xgb = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5,
                        use_label_encoder=False, eval_metric="logloss",
                        random_state=random_state, n_jobs=-1)
    xgb.fit(X_train_proc, y_train)
    xgb_pred = xgb.predict(X_test_proc)
    xgb_proba = xgb.predict_proba(X_test_proc)[:,1]
    print("\nXGBoost results:")
    print(classification_report(y_test, xgb_pred))
    print("Confusion matrix:\n", confusion_matrix(y_test, xgb_pred))
    try:
        print("ROC AUC:", roc_auc_score(y_test, xgb_proba))
    except Exception:
        pass
    xgb_acc = accuracy_score(y_test, xgb_pred)

    # choose best
    if xgb_acc >= rf_acc:
        best = xgb
        best_name = "xgboost"
        best_score = xgb_acc
    else:
        best = rf
        best_name = "random_forest"
        best_score = rf_acc

    print(f"\nSelected best model: {best_name} (accuracy: {best_score:.4f})")

    # Save the model and scaler and feature column order (columns after preprocess)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Save model artifact with scaler and feature names
    artifact = {
        "model": best,
        "scaler": scaler,
        "feature_columns": X_train_proc.columns.tolist()
    }
    joblib.dump(artifact, out_path)
    print(f"Saved model to {out_path}")

    # Save test predictions for inspection
    test_df = X_test_proc.copy()
    test_df["true"] = y_test.values
    test_df["pred"] = best.predict(X_test_proc)
    test_df["pred_proba"] = best.predict_proba(X_test_proc)[:,1]
    test_df.to_csv(out_path.parent / "test_predictions.csv", index=False)
    print(f"Saved test predictions to {out_path.parent / 'test_predictions.csv'}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/pneumonia_tabular.csv")
    parser.add_argument("--out", default="models/tabular_model.pkl")
    args = parser.parse_args()
    train(args.csv, args.out)
