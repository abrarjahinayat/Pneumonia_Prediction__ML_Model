# src/train_image.py
import sys
from pathlib import Path
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from data_prep import image_generators

def build_model(input_shape=(224,224,3)):
    base = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    x = GlobalAveragePooling2D()(base.output)
    x = Dropout(0.3)(x)
    x = Dense(128, activation='relu')(x)
    out = Dense(1, activation='sigmoid')(x)
    model = Model(inputs=base.input, outputs=out)
    # freeze base for initial training
    for layer in base.layers:
        layer.trainable = False
    model.compile(optimizer=Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])
    return model

def train(train_dir, val_dir, out_path="models/image_model.h5", epochs=8, batch_size=16):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    train_gen, val_gen = image_generators(train_dir, val_dir, batch_size=batch_size)
    model = build_model()
    callbacks = [
        ModelCheckpoint(out_path, save_best_only=True, monitor='val_accuracy', mode='max'),
        EarlyStopping(monitor='val_accuracy', patience=4, restore_best_weights=True)
    ]
    model.fit(train_gen, validation_data=val_gen, epochs=epochs, callbacks=callbacks)
    model.save(out_path)
    print("Saved image model to", out_path)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python src/train_image.py data/images/train data/images/val")
        sys.exit(1)
    train_dir = sys.argv[1]
    val_dir = sys.argv[2]
    train(train_dir, val_dir)
