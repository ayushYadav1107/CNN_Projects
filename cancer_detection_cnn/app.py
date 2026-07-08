"""
Cancer Detection CNN - Flask Web Application
Serves predictions for breast ultrasound images (Benign vs Malignant).
Deploy to Render WITHOUT a Dockerfile (native Python environment).
"""

import os
import numpy as np
from flask import Flask, request, render_template, jsonify
from PIL import Image
import io

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TF warnings

import tensorflow as tf

from model import build_model, CLASS_NAMES, IMG_SIZE

app = Flask(__name__)

# --- Load Model ---
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'cancer_model.keras')
model = None


def get_model():
    """Lazy-load the model on first request."""
    global model
    if model is None:
        if os.path.exists(MODEL_PATH):
            print(f"Loading model from {MODEL_PATH}...")
            model = tf.keras.models.load_model(MODEL_PATH)
            print("Model loaded successfully!")
        else:
            print(f"WARNING: Model file not found at {MODEL_PATH}")
            print("Please run train.py first to generate the model weights.")
            # Build the model with random weights as fallback (for demo purposes)
            model = build_model()
            print("Using untrained model (random weights) for demo.")
    return model


def preprocess_image(image_bytes):
    """Preprocess uploaded image for prediction."""
    img = Image.open(io.BytesIO(image_bytes))
    img = img.convert('L')  # Convert to grayscale
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype='float32') / 255.0
    img_array = np.expand_dims(img_array, axis=-1)  # Add channel dim
    img_array = np.expand_dims(img_array, axis=0)    # Add batch dim
    return img_array


@app.route('/')
def index():
    """Render the upload form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Accept an image and return the prediction."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        image_bytes = file.read()
        img_array = preprocess_image(image_bytes)

        m = get_model()
        prediction = m.predict(img_array, verbose=0)
        prob_malignant = float(prediction[0][0])
        prob_benign = 1.0 - prob_malignant

        # Threshold at 0.5
        if prob_malignant >= 0.5:
            predicted_label = 'Malignant'
            confidence = prob_malignant * 100
        else:
            predicted_label = 'Benign / Normal'
            confidence = prob_benign * 100

        return jsonify({
            'prediction': predicted_label,
            'confidence': f"{confidence:.2f}%",
            'probabilities': {
                'Benign / Normal': f"{prob_benign * 100:.2f}%",
                'Malignant': f"{prob_malignant * 100:.2f}%"
            }
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health')
def health():
    """Health check endpoint for Render."""
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})


if __name__ == '__main__':
    # Pre-load the model
    get_model()
    port = int(os.environ.get('PORT', 5001))
    app.run(host='0.0.0.0', port=port, debug=False)
