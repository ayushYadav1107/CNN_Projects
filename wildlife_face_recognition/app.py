"""
Wildlife Face Recognition CNN - Flask Web Application
Serves predictions for animal face images (Cat, Dog, Wildlife).
Deploy to Render using the included Dockerfile.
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
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'wildlife_model.keras')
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
            model = build_model(num_classes=3)
            print("Using untrained model (random weights) for demo.")
    return model


def preprocess_image(image_bytes):
    """Preprocess uploaded image for prediction."""
    img = Image.open(io.BytesIO(image_bytes))
    img = img.convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype='float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)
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
        predictions = m.predict(img_array, verbose=0)
        predicted_class_idx = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted_class_idx]) * 100

        predicted_label = CLASS_NAMES[predicted_class_idx].capitalize()

        # Get all class probabilities
        class_probs = {
            CLASS_NAMES[i].capitalize(): f"{float(predictions[0][i]) * 100:.2f}%"
            for i in range(len(CLASS_NAMES))
        }

        return jsonify({
            'prediction': predicted_label,
            'confidence': f"{confidence:.2f}%",
            'probabilities': class_probs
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
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
