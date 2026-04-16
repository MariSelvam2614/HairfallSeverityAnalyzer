# train_model.py
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import os
import json

# -----------------------------
# CONFIGURATION
# -----------------------------
DATASET_DIR = 'dataset'  # Must contain two folders: 'bald' and 'not_bald'
MODEL_DIR = 'model'
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_WIDTH, IMG_HEIGHT = 150, 150
BATCH_SIZE = 16
EPOCHS = 20  # Increased slightly for better accuracy

# -----------------------------
# DATA PREPROCESSING
# -----------------------------
datagen = ImageDataGenerator(
    rescale=1.0/255,
    validation_split=0.2,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

train_data = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_WIDTH, IMG_HEIGHT),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

val_data = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_WIDTH, IMG_HEIGHT),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

# Save class indices
with open(os.path.join(MODEL_DIR, 'class_indices.json'), 'w') as f:
    json.dump(train_data.class_indices, f, indent=4)

# -----------------------------
# MODEL ARCHITECTURE
# -----------------------------
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')  # Binary classification
])

# -----------------------------
# COMPILE MODEL
# -----------------------------
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# -----------------------------
# TRAIN MODEL
# -----------------------------
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    verbose=1
)

# -----------------------------
# SAVE MODEL
# -----------------------------
model.save(os.path.join(MODEL_DIR, 'hair_fall_model.h5'))
print("✅ Model training complete and saved successfully!")

# Optional: Evaluate
val_loss, val_acc = model.evaluate(val_data)
print(f"📊 Validation Accuracy: {val_acc:.2f}")
