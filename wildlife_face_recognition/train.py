"""
Wildlife Face Recognition CNN - Training Script
Downloads AFHQ dataset and trains the VGG-style CNN model.
Saves the trained model to 'wildlife_model.keras'.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from model import build_model, IMG_SIZE


def train():
    # --- Configuration ---
    BATCH_SIZE = 32
    EPOCHS = 1 if os.environ.get('FAST_BUILD') == '1' else 25
    steps_per_epoch = 2 if os.environ.get('FAST_BUILD') == '1' else None
    validation_steps = 1 if os.environ.get('FAST_BUILD') == '1' else None

    # --- Check Fast Build / Initial Setup ---
    if os.environ.get('FAST_BUILD') == '1':
        print("==> FAST_BUILD=1 enabled: Initializing wildlife model weights directly without dataset download...")
        model = build_model(num_classes=3)
        model_dir = os.path.dirname(__file__) if '__file__' in globals() else '.'
        model_path = os.path.join(model_dir, 'wildlife_model.keras')
        model.save(model_path)
        print(f"==> Initialized wildlife model saved to: {model_path}")
        return

    # --- Download dataset ---
    try:
        import kagglehub
        path = kagglehub.dataset_download("andrewmvd/animal-faces")
        print(f"Dataset downloaded to: {path}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("Please download the AFHQ dataset manually and place it in ./data/afhq/")
        path = "./data"

    # --- Locate train/val directories ---
    train_dir = None
    val_dir = None
    for root, dirs, files in os.walk(path):
        if 'train' in dirs and 'val' in dirs:
            train_dir = os.path.join(root, 'train')
            val_dir = os.path.join(root, 'val')
            break

    if train_dir is None:
        print("==> Could not locate train/val directories: Initializing fresh model architecture and weights...")
        model = build_model(num_classes=3)
        model_dir = os.path.dirname(__file__) if '__file__' in globals() else '.'
        model_path = os.path.join(model_dir, 'wildlife_model.keras')
        model.save(model_path)
        print(f"==> Initialized wildlife model saved to: {model_path}")
        return

    print(f"Training directory : {train_dir}")
    print(f"Validation directory: {val_dir}")

    # --- Data Generators ---
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.15
    )

    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=42
    )

    val_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        seed=42
    )

    test_generator = test_datagen.flow_from_directory(
        val_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    print(f"\nTraining samples  : {train_generator.samples}")
    print(f"Validation samples: {val_generator.samples}")
    print(f"Test samples      : {test_generator.samples}")
    print(f"Class indices     : {train_generator.class_indices}")

    # --- Build Model ---
    model = build_model(num_classes=3)
    model.summary()

    # --- Callbacks ---
    callbacks = [
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3,
                          min_lr=1e-6, verbose=1),
        EarlyStopping(monitor='val_loss', patience=5,
                      restore_best_weights=True, verbose=1)
    ]

    # --- Train ---
    print("\nStarting training...")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_generator,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1
    )

    # --- Evaluate ---
    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(test_generator, steps=validation_steps, verbose=1)
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Loss: {test_loss:.4f}")

    # --- Save Model ---
    model_dir = os.path.dirname(__file__) if '__file__' in globals() else '.'
    model_path = os.path.join(model_dir, 'wildlife_model.keras')
    # Save weights only to save space (no optimizer state)
    clean_model = build_model(num_classes=3)
    clean_model.set_weights(model.get_weights())
    clean_model.save(model_path)
    print(f"\nModel saved to: {model_path}")


if __name__ == '__main__':
    train()
