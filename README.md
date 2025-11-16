✅ Folder Structure
project/
│
├── data/
│   ├── generate_balanced_tabular_5000.py
│   ├── pneumonia_tabular_5000.csv
│   └── (image folders if available)
│
├── models/
│   ├── tabular_model_new.pkl
│   ├── image_model.h5  (optional)
│   └── combined_test_preds_new.csv
│
├── src/
│   ├── train_tabular_new.py
│   ├── train_combined.py
│   ├── app.py
│   └── data_prep.py   (for image preprocessing)
│
├── README.md
└── requirements.txt

📦 1. Install all dependencies

Run:

pip install -r requirements.txt


If you don’t have requirements.txt, install manually:

pip install numpy pandas scikit-learn xgboost flask joblib tensorflow pillow

🧪 2. Generate a new balanced 5000-row tabular dataset

This file generates:

data/pneumonia_tabular_5000.csv


Run:

python data/generate_balanced_tabular_5000.py


Expected output:

Saves a balanced dataset (about 2500 Normal / 2500 Pneumonia)

Shows class distribution in terminal

📈 3. Train the Tabular Model

This trains a new XGBoost model on the generated CSV and saves:

models/tabular_model_new.pkl


Run the training script:

python src/train_tabular_new.py --csv data/pneumonia_tabular_5000.csv --out models/tabular_model_new.pkl


This will print:

Accuracy

Confusion Matrix

Precision / Recall / F1

ROC-AUC

Show these results to your teacher.

🔗 4. Train Combined Model (Tabular + Image)

If you have an image model:

python src/train_combined.py \
    --csv data/pneumonia_tabular_5000.csv \
    --tab_model models/tabular_model_new.pkl \
    --image_model models/image_model.h5 \
    --image_test_dir data/images/test \
    --out models/combined_test_preds_new.csv


If you do not have an image model:

python src/train_combined.py \
    --csv data/pneumonia_tabular_5000.csv \
    --tab_model models/tabular_model_new.pkl \
    --out models/combined_test_preds_new.csv


Outputs:

models/combined_test_preds_new.csv


And prints:

Tabular accuracy

Image accuracy (if available)

Combined accuracy

🌐 5. Run the Web App (Flask)

Make sure app.py loads:

TAB_MODEL_PATH = "models/tabular_model_new.pkl"


Then run:

python src/app.py


Open the web app:

http://127.0.0.1:5000/


This UI allows:

Tabular prediction

Image prediction (if uploaded)

Final combined prediction

Confidence percentage

Color-coded results

Advice section

🧪 6. Test Model Prediction Quickly (JSON API)

You can test model output without the web app:

curl -X POST http://127.0.0.1:5000/predict_json \
     -H "Content-Type: application/json" \
     -d "{\"age\":45,\"gender\":\"Male\",\"fever\":\"Yes\",\"cough_duration\":5,\"chest_pain\":\"No\"}"

📊 7. How to Show Accuracy to Teacher

Ask your teacher:

“Which model accuracy do you want to test?
Tabular only, Image only, or Combined?”

Then run the correct command:

Tabular Model Accuracy
python src/train_tabular_new.py --csv data/pneumonia_tabular_5000.csv --out models/tabular_model_new.pkl

Combined Model Accuracy
python src/train_combined.py \
    --csv data/pneumonia_tabular_5000.csv \
    --tab_model models/tabular_model_new.pkl \
    --out models/combined_test_preds_new.csv

Inspect combined prediction CSV
notepad models/combined_test_preds_new.csv

📑 8. Explanation You Can Tell Your Teacher

I generated a balanced 5000-row clinical dataset using Python.

Labels are informative and based on symptoms, so the model can learn.

I trained an XGBoost tabular model with StandardScaler.

I trained a combined model that averages tabular prediction and image model output.

The web app loads the trained model and performs prediction on a new user input.

The UI shows color-coded results, probability bars, and medical advice.

🧹 9. Useful Cleaning Commands

Delete old model:

del models\tabular_model_new.pkl


Regenerate CSV:

python data/generate_balanced_tabular_5000.py


Retrain everything:

python src/train_tabular_new.py
python src/train_combined.py
