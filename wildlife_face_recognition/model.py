"""
Wildlife Face Recognition CNN - Model Architecture
VGG-style 4-block CNN for classifying animal faces (Cat, Dog, Wildlife)
Input: 128x128x3 RGB images | Output: 3 classes (softmax)
"""

import tensorflow as tf
from tensorflow.keras import layers, models


# Class labels matching the AFHQ dataset directory structure
CLASS_NAMES = ['cat', 'dog', 'wild']
IMG_SIZE = 128


def build_model(num_classes=3):
    """
    Build the VGG-style CNN model for wildlife face recognition.

    Architecture (from the notebook):
    - 4 Conv Blocks with paired convolutions (32→64→128→256 filters)
    - BatchNormalization + MaxPooling + Dropout after each block
    - Dense Head: 512 → 256 → num_classes (Softmax)
    """
    model = models.Sequential([
        # --- Conv Block 1: 32 filters ---
        layers.Conv2D(32, (3, 3), activation='relu', padding='same',
                      input_shape=(IMG_SIZE, IMG_SIZE, 3)),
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
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # --- Conv Block 4: 256 filters ---
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # --- Dense Head ---
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax'),
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


if __name__ == '__main__':
    m = build_model()
    m.summary()
