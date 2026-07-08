#!/usr/bin/env bash
# Render build script for Cancer Detection CNN
# This runs during Render's build phase (no Dockerfile deployment)

set -o errexit

# Upgrade pip
pip install --upgrade pip

# Install Python dependencies
pip install -r requirements.txt

# Train the model if weights don't exist
# BreastMNIST is tiny (~780 samples, 28x28), training takes ~30 seconds
if [ ! -f "cancer_model.keras" ]; then
    echo "==> Training cancer detection model..."
    export FAST_BUILD=1
    python train.py
    echo "==> Model training complete!"
fi
