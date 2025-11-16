# src/data_prep.py
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array

IMG_SIZE = (224, 224)

# ---------- Tabular helpers ----------
def load_tabular(csv_path):
    df = pd.read_csv(csv_path)
    df = df.dropna()
    X = df.drop(columns=['pneumonia'])
    y = df['pneumonia']
    return X, y

def preprocess_tabular_train(X_train, X_val=None):
    X_train = X_train.copy()
    if X_val is not None:
        X_val = X_val.copy()
    # Convert common Yes/No to 1/0
    def bin_map(s): return 1 if str(s).lower().startswith('y') else 0
    for col in ['fever', 'chest_pain']:
        if col in X_train.columns:
            X_train[col] = X_train[col].apply(bin_map)
            if X_val is not None:
                X_val[col] = X_val[col].apply(bin_map)
    # One-hot gender
    if 'gender' in X_train.columns:
        X_train['gender_male'] = (X_train['gender'].str.lower() == 'male').astype(int)
        if X_val is not None:
            X_val['gender_male'] = (X_val['gender'].str.lower() == 'male').astype(int)
        X_train = X_train.drop(columns=['gender'])
        if X_val is not None:
            X_val = X_val.drop(columns=['gender'])
    # scale numeric
    scaler = StandardScaler()
    num_cols = ['age', 'cough_duration']
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    if X_val is not None:
        X_val[num_cols] = scaler.transform(X_val[num_cols])
    return X_train, X_val, scaler

# ---------- Image helpers ----------
def image_generators(train_dir, val_dir, batch_size=32):
    train_aug = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True
    )
    val_aug = ImageDataGenerator(rescale=1./255)
    train_gen = train_aug.flow_from_directory(
        train_dir, target_size=IMG_SIZE, class_mode='binary', batch_size=batch_size
    )
    val_gen = val_aug.flow_from_directory(
        val_dir, target_size=IMG_SIZE, class_mode='binary', batch_size=batch_size
    )
    return train_gen, val_gen

def load_image_for_prediction(path):
    img = load_img(path, target_size=IMG_SIZE, color_mode='rgb')
    arr = img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)
