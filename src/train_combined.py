# src/train_combined.py
"""
Combine tabular (new) and image model predictions, evaluate and save results.

Usage:
    python src/train_combined.py --csv data/pneumonia_tabular_5000.csv --tab_model models/tabular_model_new.pkl --out models/combined_test_preds_new.csv
"""
import argparse
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score

def preprocess_tabular_df(df, scaler):
    df = df.copy()
    df['fever'] = df['fever'].apply(lambda s: 1 if str(s).lower().startswith('y') else 0)
    df['chest_pain'] = df['chest_pain'].apply(lambda s: 1 if str(s).lower().startswith('y') else 0)
    df['gender_male'] = (df['gender'].str.lower() == 'male').astype(int)
    df = df.drop(columns=['gender'])
    # scale
    df[['age','cough_duration']] = scaler.transform(df[['age','cough_duration']])
    return df

def evaluate_and_print(y_true, y_pred, y_proba, tag):
    print(f"\n=== Evaluation: {tag} ===")
    print(classification_report(y_true, y_pred, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))
    try:
        auc = roc_auc_score(y_true, y_proba) if len(np.unique(y_true)) > 1 else float("nan")
        print(f"ROC AUC: {auc:.4f}")
    except Exception:
        pass
    print("Accuracy:", accuracy_score(y_true, y_pred))

def main(csv_path, tab_model_path, image_model_path, image_test_dir, out_path, random_state=42):
    df = pd.read_csv(csv_path)
    if "pneumonia" not in df.columns:
        raise ValueError("CSV must contain 'pneumonia' column.")
    X = df.drop(columns=["pneumonia"])
    y = df["pneumonia"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=random_state)

    art = joblib.load(tab_model_path)
    tab_model = art["model"] if isinstance(art, dict) else art
    scaler = art.get("scaler", None) if isinstance(art, dict) else None

    X_test_proc = preprocess_tabular_df(X_test.copy(), scaler)

    tab_probas = tab_model.predict_proba(X_test_proc)[:,1]
    tab_preds = (tab_probas > 0.5).astype(int)
    evaluate_and_print(y_test.values, tab_preds, tab_probas, "Tabular (new)")

    results = pd.DataFrame({
        "tab_proba": tab_probas,
        "tab_pred": tab_preds,
        "true": y_test.values
    }, index=X_test_proc.index)

    # Optional image model part: best-effort mapping (keeps behavior simple)
    img_probas = None
    if image_model_path and Path(image_model_path).exists():
        try:
            from tensorflow.keras.models import load_model
            from src.data_prep import load_image_for_prediction
            img_model = load_model(image_model_path)
            # collect images (best-effort)
            img_paths = []
            if image_test_dir and Path(image_test_dir).exists():
                p = Path(image_test_dir)
                for sub in ["NORMAL", "PNEUMONIA"]:
                    d = p / sub
                    if d.exists():
                        img_paths += [str(fp) for fp in d.iterdir() if fp.is_file()]
                if not img_paths:
                    img_paths = [str(fp) for fp in p.iterdir() if fp.is_file()]
            if img_paths:
                n = len(results)
                if len(img_paths) >= n:
                    chosen = img_paths[:n]
                else:
                    chosen = [img_paths[i % len(img_paths)] for i in range(n)]
                img_probas = []
                for pth in chosen:
                    arr = load_image_for_prediction(pth)
                    try:
                        pr = float(img_model.predict(arr)[0][0])
                    except Exception:
                        pr = np.nan
                    img_probas.append(pr)
                results = results.reset_index(drop=True)
                results["img_proba"] = img_probas
                results["img_pred"] = (results["img_proba"] > 0.5).astype('Int64')
                valid_mask = results["img_proba"].notna()
                if valid_mask.sum() > 0:
                    evaluate_and_print(results.loc[valid_mask, "true"].values,
                                       results.loc[valid_mask, "img_pred"].astype(int).values,
                                       results.loc[valid_mask, "img_proba"].fillna(0).values,
                                       "Image (best-effort)")
        except Exception as e:
            print("Image model step skipped (error):", e)

    # Combine
    if "img_proba" in results.columns and results["img_proba"].notna().any():
        results["combined_proba"] = results.apply(lambda r: (r["tab_proba"] + r["img_proba"]) / 2.0 if pd.notna(r.get("img_proba", np.nan)) else r["tab_proba"], axis=1)
    else:
        results["img_proba"] = np.nan
        results["img_pred"] = pd.NA
        results["combined_proba"] = results["tab_proba"]

    results["combined_pred"] = (results["combined_proba"] > 0.5).astype(int)
    evaluate_and_print(results["true"].values, results["combined_pred"].values, results["combined_proba"].values, "Combined (new)")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    print(f"\nSaved combined predictions to {out.resolve()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/pneumonia_tabular_5000.csv")
    parser.add_argument("--tab_model", default="models/tabular_model_new.pkl")
    parser.add_argument("--image_model", default=None)
    parser.add_argument("--image_test_dir", default="data/images/test")
    parser.add_argument("--out", default="models/combined_test_preds_new.csv")
    args = parser.parse_args()
    main(args.csv, args.tab_model, args.image_model, args.image_test_dir, args.out)
