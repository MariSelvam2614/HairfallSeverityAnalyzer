# app.py
from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import json

# Import recommendations
from recommendations import recommendations

app = Flask(__name__)

# Paths
MODEL_PATH = 'model/hair_fall_model.h5'
CLASS_INDICES_PATH = 'model/class_indices.json'

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Load class indices and invert for prediction label mapping
with open(CLASS_INDICES_PATH) as f:
    class_indices = json.load(f)
class_labels = {v: k for k, v in class_indices.items()}


def analyze_hair_fall(img_path):
    """
    Analyze image for baldness and determine severity if bald.
    """
    # Preprocess image
    img = image.load_img(img_path, target_size=(150, 150))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Model prediction (binary sigmoid output)
    prediction = model.predict(img_array)[0][0]  # value between 0 and 1
    label = "bald" if prediction >= 0.5 else "not_bald"

    if label == "not_bald":
        return label, "N/A", []  # No severity or recommendation

    # Determine severity based on confidence score
    if 0.5 <= prediction < 0.7:
        severity = "Mild Hair Fall"
    elif 0.7 <= prediction < 0.85:
        severity = "Moderate Hair Fall"
    else:
        severity = "Severe Hair Fall"

    # Fetch recommendations from recommendations.py
    advice_list = recommendations.get(severity, [])

    return label, severity, advice_list


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded!", 400

    file = request.files['file']
    if file.filename == '':
        return "No file selected!", 400

    # Save uploaded image temporarily
    upload_dir = 'uploads'
    os.makedirs(upload_dir, exist_ok=True)
    filepath = os.path.join(upload_dir, file.filename)
    file.save(filepath)

    # Analyze hair fall severity
    result, severity, advice_list = analyze_hair_fall(filepath)

    # Clean up
    os.remove(filepath)

    return render_template(
        'index.html',
        prediction=result,
        severity=severity,
        advice_list=advice_list
    )


if __name__ == '__main__':
    app.run(debug=True)
