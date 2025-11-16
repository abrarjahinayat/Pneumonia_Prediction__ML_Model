# src/model_utils.py
import joblib
from tensorflow.keras.models import load_model

def load_tabular(path="models/tabular_model.pkl"):
    obj = joblib.load(path)
    return obj["model"], obj["scaler"]

def load_image(path="models/image_model.h5"):
    return load_model(path)
