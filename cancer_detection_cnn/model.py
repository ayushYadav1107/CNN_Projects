"""
Cancer Detection CNN - Model Architecture
VGG-style 3-block CNN for breast cancer detection from ultrasound images.
Input: 28x28x1 grayscale images | Output: Binary (Benign vs Malignant)
"""

import tensorflow as tf
from tensorflow.keras import layers, models


# Class labels for binary classification
CLASS_NAMES = ['Benign/Normal', 'Malignant']
IMG_SIZE = 28


def build_model():
    """
    Build the CNN model for breast cancer detection.

    Architecture (from the notebook):
    - 3 Conv Blocks with paired convolutions (32→64→128 filters)
    - BatchNormalization + MaxPooling + Dropout after each block
    - Dense Head: 128 → 64 → 1 (Sigmoid)
    - Binary classification with binary_crossentropy
    """
    model = models.Sequential([
        # --- Conv Block 1: 32 filters ---
        layers.Conv2D(32, (3, 3), activation='relu', padding='same',
                      input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # --- Conv Block 2: 64 filters ---
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # --- Conv Block 3: 128 filters ---
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # --- Dense Head ---
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid'),
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


if __name__ == '__main__':
    m = build_model()
    m.summary()
