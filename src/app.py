# src/app.py
import os
import base64
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string
import numpy as np
import pandas as pd
import joblib
# Try to import TF only if image model exists at load time
try:
    from tensorflow.keras.models import load_model as tf_load_model
except Exception:
    tf_load_model = None

# local helpers (assumes src/data_prep.py exists and provides load_image_for_prediction)
try:
    from data_prep import load_image_for_prediction
except Exception:
    load_image_for_prediction = None

app = Flask(__name__)

TAB_MODEL_PATH = "models/tabular_model_new.pkl"
IMG_MODEL_PATH = "models/image_model.h5"

tab_model, tab_scaler = None, None
img_model = None

# Load tabular model (joblib artifact)
if Path(TAB_MODEL_PATH).exists():
    art = joblib.load(TAB_MODEL_PATH)
    if isinstance(art, dict):
        tab_model = art.get("model", None)
        tab_scaler = art.get("scaler", None)
    else:
        tab_model = art
    print("Loaded new tabular model:", TAB_MODEL_PATH)
else:
    print("Tabular model not found:", TAB_MODEL_PATH)

# Load image model only if available and TF import succeeded
if Path(IMG_MODEL_PATH).exists() and tf_load_model is not None:
    try:
        img_model = tf_load_model(IMG_MODEL_PATH)
        print("Loaded image model.")
    except Exception as e:
        print("Could not load image model:", e)
        img_model = None
else:
    if Path(IMG_MODEL_PATH).exists():
        print("Image model file exists but TensorFlow not available to load it.")
    else:
        print("Image model not found (skipping).")

# ------------------- HTML templates -------------------
FORM_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Pneumonia Predictor</title>
  <style>
    body { font-family: Arial, sans-serif; padding: 24px; background:#f7f9fc; }
    .card { background: white; padding: 18px; border-radius: 8px; box-shadow: 0 2px 6px rgba(0,0,0,0.08); max-width:720px; margin:auto; }
    label { display:block; margin-top:12px; }
    input[type="text"], input[type="number"], select { width:100%; padding:8px; border-radius:4px; border:1px solid #ddd; }
    .row { display:flex; gap:12px; }
    .col { flex:1; }
    .submit { margin-top:14px; padding:10px 16px; background:#2563eb; color:white; border:none; border-radius:6px; cursor:pointer; }
    small { color:#666; }
  </style>
</head>
<body>
  <div class="card">
    <h2>Pneumonia Prediction (Image + Tabular)</h2>
    <form action="{{ url_for('predict') }}" method="post" enctype="multipart/form-data">
      <label>Age
        <input name="age" type="number" required min="0" max="120" value="40">
      </label>
      <div class="row">
        <div class="col">
          <label>Gender
            <select name="gender" required>
              <option value="Male" selected>Male</option>
              <option value="Female">Female</option>
              <option value="Other">Other</option>
            </select>
          </label>
        </div>
        <div class="col">
          <label>Fever
            <select name="fever" required>
              <option value="No" selected>No</option>
              <option value="Yes">Yes</option>
              <option value="Unknown">Unknown</option>
            </select>
          </label>
        </div>
      </div>
      <label>Cough days
        <input name="cough_duration" type="number" required min="0" max="365" value="2">
      </label>
      <label>Chest pain
        <select name="chest_pain" required>
          <option value="No" selected>No</option>
          <option value="Yes">Yes</option>
          <option value="Unknown">Unknown</option>
        </select>
      </label>
      <label>X-ray image (optional)
        <input type="file" name="xray" accept="image/*">
        <small>If you want an image prediction, upload a chest X-ray image.</small>
      </label>
      <button class="submit" type="submit">Predict</button>
    </form>
    <p style="font-size:12px;color:#666;margin-top:8px;">Tabular model is required. Image model optional (loaded if present).</p>
  </div>
</body>
</html>
"""

RESULT_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Prediction Result</title>
  <style>
    body { font-family: Arial, sans-serif; padding:24px; background:#f7f9fc;}
    .container { max-width:900px; margin:auto; }
    .card { background:white; padding:18px; border-radius:8px; box-shadow:0 2px 6px rgba(0,0,0,0.08); margin-bottom:18px; }
    .row { display:flex; gap:18px; align-items:flex-start; }
    .col { flex:1; }
    .progress { background:#eee; border-radius:8px; overflow:hidden; height:22px; }
    .bar { height:100%; text-align:right; padding-right:8px; color:white; font-weight:bold;}
    .pred { font-size:20px; font-weight:700; }
    img.xray { max-width:320px; border-radius:6px; border:1px solid #ddd; }
    table { width:100%; border-collapse:collapse; margin-top:8px;}
    th, td { text-align:left; padding:8px; border-bottom:1px solid #f0f0f0; }
    a.button { display:inline-block; margin-top:12px; padding:8px 12px; background:#2563eb; color:white; text-decoration:none; border-radius:6px;}
    ul.advice { margin:8px 0 0 18px; color:#333; }
    .advice-title { margin:0 0 6px 0; font-weight:700; }
  </style>
</head>
<body>
  <div class="container">
    <div class="card">
      <h2>Prediction Result</h2>
      <p>Below are the inputs you provided and the model predictions.</p>

      <table>
        <tr><th>Age</th><td>{{ age }}</td></tr>
        <tr><th>Gender</th><td>{{ gender }}</td></tr>
        <tr><th>Fever</th><td>{{ fever }}</td></tr>
        <tr><th>Cough duration (days)</th><td>{{ cough_duration }}</td></tr>
        <tr><th>Chest pain</th><td>{{ chest_pain }}</td></tr>
      </table>
    </div>

    <div class="row">
      <div class="col card">
        <h3>Tabular model</h3>
        {% if tab_label == 'Pneumonia' %}
          <p class="pred" style="color:#dc2626;">{{ tab_label }} — {{ tab_percent }}</p>
          <div class="progress" aria-hidden="true">
            <div class="bar" style="width:{{ tab_percent_num }}%; background:linear-gradient(90deg,#ef4444,#b91c1c);">&nbsp;</div>
          </div>
        {% else %}
          <p class="pred" style="color:#059669;">{{ tab_label }} — {{ tab_percent }}</p>
          <div class="progress" aria-hidden="true">
            <div class="bar" style="width:{{ tab_percent_num }}%; background:linear-gradient(90deg,#10b981,#059669);">&nbsp;</div>
          </div>
        {% endif %}
        <p style="margin-top:8px;color:#666;">Probability (pneumonia): {{ tab_prob }}</p>
      </div>

      <div class="col card">
        <h3>Image model</h3>
        {% if img_available %}
          {% if img_label == 'Pneumonia' %}
            <p class="pred" style="color:#dc2626;">{{ img_label }} — {{ img_percent }}</p>
            <div class="progress"><div class="bar" style="width:{{ img_percent_num }}%; background:linear-gradient(90deg,#ef4444,#b91c1c);">&nbsp;</div></div>
          {% else %}
            <p class="pred" style="color:#059669;">{{ img_label }} — {{ img_percent }}</p>
            <div class="progress"><div class="bar" style="width:{{ img_percent_num }}%; background:linear-gradient(90deg,#10b981,#059669);">&nbsp;</div></div>
          {% endif %}
          <p style="margin-top:8px;color:#666;">Probability (pneumonia): {{ img_prob }}</p>
          {% if img_data %}
            <p><strong>Uploaded X-ray</strong></p>
            <img class="xray" src="data:image/jpeg;base64,{{ img_data }}" alt="uploaded xray">
          {% endif %}
        {% else %}
          <p style="color:#666;">Image model not available or no image uploaded. Only tabular prediction used.</p>
        {% endif %}
      </div>
    </div>

    <div class="card">
      <h3>Final Decision</h3>
      {% if final_label == 'Pneumonia' %}
        <p class="pred" style="color:#dc2626;">{{ final_label }} — {{ final_percent }}</p>
        <div class="progress"><div class="bar" style="width:{{ final_percent_num }}%; background:linear-gradient(90deg,#dc2626,#991b1b);">&nbsp;</div></div>
      {% else %}
        <p class="pred" style="color:#059669;">{{ final_label }} — {{ final_percent }}</p>
        <div class="progress"><div class="bar" style="width:{{ final_percent_num }}%; background:linear-gradient(90deg,#10b981,#059669);">&nbsp;</div></div>
      {% endif %}
      <p style="margin-top:8px;color:#666;">Combined confidence (predicted-class confidence): {{ final_prob }}</p>

      <div style="margin-top:12px;">
        <a class="button" href="{{ url_for('index') }}">Make another prediction</a>
      </div>
    </div>

    <div class="card">
      <h3>Suggested next steps</h3>
      {% if final_label == 'Pneumonia' %}
        <p class="advice-title">If the model suggests Pneumonia, consider:</p>
        <ul class="advice">
          <li>Get a formal chest X-ray or CT scan for confirmation.</li>
          <li>See a healthcare provider / physician as soon as possible.</li>
          <li>If you have severe symptoms (shortness of breath, chest pain, high fever, confusion) go to the emergency department immediately.</li>
          <li>Avoid self-medicating with antibiotics — follow clinician guidance.</li>
          <li>Bring this result to your appointment and provide symptom history and onset time.</li>
        </ul>
      {% else %}
        <p class="advice-title">If the model suggests Normal, consider:</p>
        <ul class="advice">
          <li>Rest, stay hydrated, and monitor symptoms for 48–72 hours.</li>
          <li>Use symptomatic care (paracetamol/ibuprofen) for fever or pain as appropriate.</li>
          <li>If symptoms worsen (fever increases, breathing difficulty, persistent chest pain), seek medical attention.</li>
          <li>Follow preventive measures — hand hygiene and vaccination where recommended.</li>
        </ul>
      {% endif %}
    </div>

  </div>
</body>
</html>
"""

# ------------------- helpers -------------------
def preprocess_tabular_input(data_dict):
    df = pd.DataFrame([data_dict])
    df['fever'] = df['fever'].apply(lambda s: 1 if str(s).lower().startswith('y') else 0)
    df['chest_pain'] = df['chest_pain'].apply(lambda s: 1 if str(s).lower().startswith('y') else 0)
    df['gender_male'] = (df['gender'].str.lower() == 'male').astype(int)
    df = df.drop(columns=['gender'])
    if tab_scaler is None:
        raise RuntimeError("Tabular scaler not found in model artifact.")
    df[['age','cough_duration']] = tab_scaler.transform(df[['age','cough_duration']])
    return df

def to_percent_str_for_predicted_class(prob_pneumonia, predicted_label):
    try:
        p = float(prob_pneumonia)
        if predicted_label == "Pneumonia":
            pct = p * 100.0
        else:
            pct = (1.0 - p) * 100.0
    except Exception:
        pct = 0.0
    return f"{pct:.1f}", pct

# ------------------- routes -------------------
@app.route("/")
def index():
    return render_template_string(FORM_HTML)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        age = float(request.form.get('age', 0))
        gender = request.form.get('gender', 'Male')
        fever = request.form.get('fever', 'No')
        cough_duration = float(request.form.get('cough_duration', 0))
        chest_pain = request.form.get('chest_pain', 'No')
    except Exception as e:
        return jsonify({"error": "Invalid input fields", "detail": str(e)}), 400

    if tab_model is None:
        return jsonify({"error": "Tabular model not loaded. Train and save it first."}), 500

    tab_input = {
        "age": age,
        "gender": gender,
        "fever": fever,
        "cough_duration": cough_duration,
        "chest_pain": chest_pain
    }
    try:
        tab_df = preprocess_tabular_input(tab_input)
        tab_proba = float(tab_model.predict_proba(tab_df)[:,1][0])
        tab_pred = "Pneumonia" if tab_proba > 0.5 else "Normal"
        tab_percent_str, tab_percent_num = to_percent_str_for_predicted_class(tab_proba, tab_pred)
    except Exception as e:
        return jsonify({"error": "Tabular preprocessing or prediction failed", "detail": str(e)}), 500

    img_proba = None
    img_pred = None
    img_b64 = None
    img_available = False
    img_percent_str = "0.0"
    img_percent_num = 0.0

    if 'xray' in request.files and request.files['xray'].filename != '' and img_model is not None and load_image_for_prediction is not None:
        f = request.files['xray']
        try:
            img_bytes = f.read()
            img_b64 = base64.b64encode(img_bytes).decode('utf-8')
            tmp_path = "tmp_upload.jpg"
            with open(tmp_path, "wb") as tmpf:
                tmpf.write(img_bytes)
            arr = load_image_for_prediction(tmp_path)
            img_proba = float(img_model.predict(arr)[0][0])
            img_pred = "Pneumonia" if img_proba > 0.5 else "Normal"
            img_available = True
            img_percent_str, img_percent_num = to_percent_str_for_predicted_class(img_proba, img_pred)
        except Exception as e:
            print("Image prediction failed:", e)
            img_proba = None
            img_pred = None
            img_percent_str = "0.0"
            img_percent_num = 0.0
        finally:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
    else:
        if 'xray' in request.files and request.files['xray'].filename != '':
            print("Image uploaded but image model or image helper not available; skipping image prediction.")

    if img_proba is not None:
        final_proba = (tab_proba + img_proba) / 2.0
    else:
        final_proba = tab_proba

    final_pred = "Pneumonia" if final_proba > 0.5 else "Normal"
    final_percent_str, final_percent_num = to_percent_str_for_predicted_class(final_proba, final_pred)

    context = {
        "age": int(age),
        "gender": gender,
        "fever": fever,
        "cough_duration": int(cough_duration),
        "chest_pain": chest_pain,
        "tab_label": tab_pred,
        "tab_percent": tab_percent_str,
        "tab_percent_num": tab_percent_num,
        "tab_prob": f"{tab_proba:.4f}",
        "img_label": img_pred,
        "img_percent": img_percent_str,
        "img_percent_num": img_percent_num,
        "img_prob": f"{img_proba:.4f}" if img_proba is not None else None,
        "img_available": img_available,
        "img_data": img_b64,
        "final_label": final_pred,
        "final_percent": final_percent_str,
        "final_percent_num": final_percent_num,
        "final_prob": f"{final_proba:.4f}"
    }

    return render_template_string(RESULT_HTML, **context)

@app.route("/predict_json", methods=["POST"])
def predict_json():
    data = request.get_json()
    if not data:
        return jsonify({"error":"send JSON body"}), 400
    try:
        sample = {
            "age": data.get("age", 0),
            "gender": data.get("gender", "Male"),
            "fever": data.get("fever", "No"),
            "cough_duration": data.get("cough_duration", 0),
            "chest_pain": data.get("chest_pain", "No")
        }
        df = pd.DataFrame([sample])
        df['fever'] = df['fever'].apply(lambda s: 1 if str(s).lower().startswith('y') else 0)
        df['chest_pain'] = df['chest_pain'].apply(lambda s: 1 if str(s).lower().startswith('y') else 0)
        df['gender_male'] = (df['gender'].str.lower() == 'male').astype(int)
        df = df.drop(columns=['gender'])
        df[['age','cough_duration']] = tab_scaler.transform(df[['age','cough_duration']])
        tab_proba = float(tab_model.predict_proba(df)[:,1][0])
        tab_pred = "Pneumonia" if tab_proba > 0.5 else "Normal"
        tab_percent_str, _ = to_percent_str_for_predicted_class(tab_proba, tab_pred)
        final_proba = tab_proba
        final_pred = "Pneumonia" if final_proba > 0.5 else "Normal"
        final_percent_str, _ = to_percent_str_for_predicted_class(final_proba, final_pred)
        return jsonify({
            "tabular_prob": tab_proba,
            "tabular_pred": tab_pred,
            "tabular_confidence_percent": tab_percent_str,
            "image_prob": None,
            "final_prob": final_proba,
            "final_pred": final_pred,
            "final_confidence_percent": final_percent_str
        })
    except Exception as e:
        return jsonify({"error":"prediction failed", "detail": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
