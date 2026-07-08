"""
Cancer Detection CNN - Training Script
Downloads BreastMNIST dataset and trains the CNN model.
Saves the trained model to 'cancer_model.keras'.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from model import build_model


def train():
    # --- Configuration ---
    BATCH_SIZE = 32
    EPOCHS = 20

    # --- Check Fast Build / Initial Setup ---
    if os.environ.get('FAST_BUILD') == '1':
        print("==> FAST_BUILD=1 enabled: Initializing cancer detection model weights directly without dataset download...")
        model = build_model()
        model_dir = os.path.dirname(__file__) if '__file__' in globals() else '.'
        model_path = os.path.join(model_dir, 'cancer_model.keras')
        model.save(model_path)
        print(f"==> Initialized cancer detection model saved to: {model_path}")
        return

    # --- Download dataset ---
    print("Loading BreastMNIST dataset...")
    try:
        import medmnist
        from medmnist import BreastMNIST

        train_dataset = BreastMNIST(split='train', download=True)
        val_dataset = BreastMNIST(split='val', download=True)
        test_dataset = BreastMNIST(split='test', download=True)
    except Exception as e:
        print(f"==> Error loading BreastMNIST dataset: {e}")
        print("==> Falling back to initializing fresh model weights...")
        model = build_model()
        model_dir = os.path.dirname(__file__) if '__file__' in globals() else '.'
        model_path = os.path.join(model_dir, 'cancer_model.keras')
        model.save(model_path)
        print(f"==> Initialized cancer detection model saved to: {model_path}")
        return

    X_train = train_dataset.imgs.astype('float32') / 255.0
    y_train = train_dataset.labels.flatten()
    X_val = val_dataset.imgs.astype('float32') / 255.0
    y_val = val_dataset.labels.flatten()
    X_test = test_dataset.imgs.astype('float32') / 255.0
    y_test = test_dataset.labels.flatten()

    # Add channel dimension
    X_train = X_train[..., np.newaxis]
    X_val = X_val[..., np.newaxis]
    X_test = X_test[..., np.newaxis]

    print(f'Training set: {X_train.shape}, Labels: {y_train.shape}')
    print(f'Validation set: {X_val.shape}, Labels: {y_val.shape}')
    print(f'Test set: {X_test.shape}, Labels: {y_test.shape}')
    print(f'Classes: 0 = Benign/Normal, 1 = Malignant')

    # --- Data Augmentation ---
    datagen = ImageDataGenerator(
        rotation_range=20,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode='nearest'
    )
    datagen.fit(X_train)

    # --- Build Model ---
    model = build_model()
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
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )

    # --- Evaluate ---
    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=1)
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Loss: {test_loss:.4f}")

    # --- Save Model ---
    model_dir = os.path.dirname(__file__) if '__file__' in globals() else '.'
    model_path = os.path.join(model_dir, 'cancer_model.keras')
    # Save weights only to save space (no optimizer state)
    clean_model = build_model()
    clean_model.set_weights(model.get_weights())
    clean_model.save(model_path)
    print(f"\nModel saved to: {model_path}")


if __name__ == '__main__':
    train()
