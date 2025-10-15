from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import numpy as np
from tensorflow.keras.models import load_model
import pickle
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
from custom_lstm import LSTM  # Adjust for your NLP model

app = Flask(__name__)
CORS(app)  # Allow React frontend requests

# -------------------------------
# Load models
# -------------------------------
try:
    image_model = load_model('model/resnet50_classifier.h5')
    print("✅ Image model loaded")
except Exception as e:
    print(f"❌ Error loading image model: {e}")

try:
    nlp_model = load_model('model/aih_nlp.h5', custom_objects={'LSTM': LSTM})
    print("✅ NLP model loaded")
except Exception as e:
    print(f"❌ Error loading NLP model: {e}")

try:
    with open('model/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    print("✅ Label encoder loaded")
except Exception as e:
    print(f"❌ Error loading label encoder: {e}")

# -------------------------------
# Image preprocessing
# -------------------------------
def preprocess_image_file(file_path):
    img = image.load_img(file_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    return x

# -------------------------------
# Text preprocessing
# -------------------------------
def preprocess_text(text, max_len=100):
    """
    Convert text to numeric input for NLP model.
    Adjust if you used a tokenizer.
    """
    return np.array([[ord(c) for c in text.lower()[:max_len]]])

# -------------------------------
# Health check
# -------------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "Backend running"})

# -------------------------------
# Predict route
# -------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    # Check image
    if "image" not in request.files:
        return jsonify({"error": "Image file missing"}), 400
    img_file = request.files["image"]
    if img_file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Get text description
    description = request.form.get("description") or ""

    # Save uploaded image temporarily
    if not os.path.exists("uploads"):
        os.makedirs("uploads")
    img_path = os.path.join("uploads", img_file.filename)
    img_file.save(img_path)

    try:
        # Image prediction
        img_input = preprocess_image_file(img_path)
        img_pred = image_model.predict(img_input)
        img_class_idx = int(np.argmax(img_pred, axis=1)[0])
        img_conf = float(np.max(img_pred)) * 100
        img_label = le.inverse_transform([img_class_idx])[0]

        # Text prediction
        txt_input = preprocess_text(description)
        txt_pred = nlp_model.predict(txt_input)
        txt_class_idx = int(np.argmax(txt_pred, axis=1)[0])
        txt_label = le.inverse_transform([txt_class_idx])[0]
        txt_conf = float(np.max(txt_pred)) * 100

        # Decide final prediction based on image confidence
        if img_conf >= 95:
            final_label = img_label
            confidence = img_conf
        else:
            final_label = txt_label
            confidence = txt_conf

        response = {
            "disease": final_label,
            "confidence": round(confidence, 2),
            "recommendation": "Consult a dermatologist for precise treatment."
        }
    finally:
        # Remove uploaded image
        if os.path.exists(img_path):
            os.remove(img_path)

    return jsonify(response)

# -------------------------------
# Run server
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
