import argparse
import pandas as pd
from collections import Counter
from sklearn.metrics import classification_report, confusion_matrix
import joblib

def main(csv_path, model_path=None):
    print("\n=== Checking Tabular Dataset Imbalance ===\n")
    df = pd.read_csv(csv_path)

    # ----------------------------
    # 1. Basic stats
    # ----------------------------
    print("Dataset shape:", df.shape)
    print("\nColumns:", df.columns.tolist())

    # ----------------------------
    # 2. Class distribution
    # ----------------------------
    counts = df["pneumonia"].value_counts()
    total = len(df)
    print("\nClass Distribution (0 = Normal, 1 = Pneumonia):")
    for cls, cnt in counts.items():
        pct = (cnt / total) * 100
        print(f"  Class {cls}: {cnt} samples ({pct:.2f}%)")

    # imbalance ratio
    if 0 in counts and 1 in counts:
        imbalance_ratio = round(max(counts) / min(counts), 2)
        print(f"\nImbalance Ratio (major/minor): {imbalance_ratio} : 1")
    else:
        print("\nCannot compute imbalance ratio (missing one class).")

    # ----------------------------
    # 3. If model is provided → evaluate imbalance impact
    # ----------------------------
    if model_path:
        print("\n=== Evaluating Model on the Same Dataset (Optional) ===")
        artifact = joblib.load(model_path)

        model = artifact["model"]
        scaler = artifact["scaler"]

        # preprocess the df
        tmp = df.copy()
        tmp["fever"] = tmp["fever"].apply(lambda x: 1 if str(x).lower().startswith("y") else 0)
        tmp["chest_pain"] = tmp["chest_pain"].apply(lambda x: 1 if str(x).lower().startswith("y") else 0)
        tmp["gender_male"] = (tmp["gender"].str.lower() == "male").astype(int)
        tmp = tmp.drop(columns=["gender"])

        # scale
        tmp[["age", "cough_duration"]] = scaler.transform(tmp[["age", "cough_duration"]])

        X = tmp.drop(columns=["pneumonia"])
        y = tmp["pneumonia"]

        preds = model.predict(X)

        # classification report
        print("\nClassification Report:")
        print(classification_report(y, preds, digits=4))

        # confusion matrix
        print("Confusion Matrix:")
        print(confusion_matrix(y, preds))

    print("\n=== Done ===\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to pneumonia_tabular.csv")
    parser.add_argument("--model", required=False, help="Path to tabular_model.pkl")
    args = parser.parse_args()

    main(args.csv, args.model)
