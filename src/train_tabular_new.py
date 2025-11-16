# src/train_tabular_new.py
"""
Train XGBoost on the new balanced 5000-row tabular CSV.
Usage:
    python src/train_tabular_new.py --csv data/pneumonia_tabular_5000.csv --out models/tabular_model_new.pkl
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
from xgboost import XGBClassifier

def load_preprocess(csv_path):
    df = pd.read_csv(csv_path)
    if "pneumonia" not in df.columns:
        raise ValueError("CSV must contain 'pneumonia' column.")
    df = df.copy()
    # map yes/no -> 1/0
    df["fever"] = df["fever"].apply(lambda s: 1 if str(s).lower().startswith("y") else 0)
    df["chest_pain"] = df["chest_pain"].apply(lambda s: 1 if str(s).lower().startswith("y") else 0)
    df["gender_male"] = (df["gender"].str.lower() == "male").astype(int)
    df = df.drop(columns=["gender"])
    X = df.drop(columns=["pneumonia"])
    y = df["pneumonia"].astype(int)
    return X, y

def main(csv_path, out_path, random_state=42):
    X, y = load_preprocess(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                        stratify=y, random_state=random_state)
    # scale numeric features
    scaler = StandardScaler()
    num_cols = ["age", "cough_duration"]
    X_train = X_train.copy(); X_test = X_test.copy()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    # Train XGBoost (balanced dataset -> scale_pos_weight ~=1)
    model = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5,
                          use_label_encoder=False, eval_metric="logloss",
                          random_state=random_state, n_jobs=-1)
    print("Fitting XGBoost...")
    model.fit(X_train, y_train)

    # Evaluate
    preds = model.predict(X_test)
    pred_proba = model.predict_proba(X_test)[:,1]
    print("\n=== Test evaluation ===")
    print("Accuracy:", accuracy_score(y_test, preds))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))
    print("Classification report:\n", classification_report(y_test, preds, digits=4))
    try:
        print("ROC AUC:", roc_auc_score(y_test, pred_proba))
    except Exception:
        pass

    # Save artifact
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "scaler": scaler,
        "feature_columns": X_train.columns.tolist()
    }
    joblib.dump(artifact, out_path)
    print(f"Saved model artifact to: {out_path.resolve()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/pneumonia_tabular_5000.csv")
    parser.add_argument("--out", default="models/tabular_model_new.pkl")
    args = parser.parse_args()
    main(args.csv, args.out)
