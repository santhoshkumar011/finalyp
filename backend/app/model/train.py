"""
Training script for diabetic retinopathy detection model.
Implements transfer learning with EfficientNet-B3 and CBAM.
"""

import os
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from pathlib import Path
from typing import Tuple
from app.model.model import (
    create_dr_model_with_augmentation,
    compile_model,
    get_model_summary
)
from app.utils.preprocessing import ImagePreprocessor


def train_model(
    data_dir: str = "../dataset",
    model_save_path: str = "models/dr_model.h5",
    epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    validation_split: float = 0.2,
    test_split: float = 0.1
):
    """
    Train diabetic retinopathy detection model.
    
    Args:
        data_dir: Path to dataset directory
        model_save_path: Path to save trained model
        epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
        validation_split: Validation split ratio
        test_split: Test split ratio
    """
    
    print("=" * 80)
    print("Diabetic Retinopathy Detection Model Training")
    print("=" * 80)
    
    # Create necessary directories
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    # Check if dataset exists
    if not os.path.exists(data_dir):
        print(f"Dataset directory not found: {data_dir}")
        print("Please download the APTOS 2019 Blindness Detection Dataset")
        print("from: https://www.kaggle.com/c/aptos2019-blindness-detection/data")
        return
    
    # Load images and labels
    print("\nLoading dataset...")
    preprocessor = ImagePreprocessor(target_size=(224, 224))
    
    # Load APTOS 2019 dataset
    csv_path = os.path.join(data_dir, "train.csv")
    images_dir = os.path.join(data_dir, "train_images")
    
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        return
    
    if not os.path.exists(images_dir):
        print(f"Images directory not found: {images_dir}")
        return
    
    # Read CSV
    df = pd.read_csv(csv_path)
    
    # Create file paths and labels lists
    file_paths = []
    label_values = []
    
    for idx, row in df.iterrows():
        img_path = os.path.join(images_dir, row['id_code'] + '.png')
        if os.path.exists(img_path):
            file_paths.append(img_path)
            label_values.append(int(row['diagnosis']))
    
    file_paths = np.array(file_paths)
    label_values = np.array(label_values)
    
    print(f"Found {len(file_paths)} images")
    
    # Split data
    X_train_paths, X_temp_paths, y_train, y_temp = train_test_split(
        file_paths, label_values, test_size=(validation_split + test_split), random_state=42
    )
    X_val_paths, X_test_paths, y_val, y_test = train_test_split(
        X_temp_paths, y_temp, test_size=(test_split / (validation_split + test_split)), random_state=42
    )
    
    # Function to load and preprocess image
    def load_image(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_png(img, channels=3)
        img = tf.image.resize(img, (224, 224))
        img = img / 255.0
        label = tf.one_hot(label, 5)  # One-hot encode to 5 classes
        return img, label
    
    # Create datasets
    train_ds = tf.data.Dataset.from_tensor_slices((X_train_paths, y_train))
    val_ds = tf.data.Dataset.from_tensor_slices((X_val_paths, y_val))
    test_ds = tf.data.Dataset.from_tensor_slices((X_test_paths, y_test))
    
    # Map loading function and batch
    train_ds = train_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    print(f"Training samples: {len(X_train_paths)}")
    print(f"Validation samples: {len(X_val_paths)}")
    print(f"Test samples: {len(X_test_paths)}")
    
    # Create model
    print("\nCreating model...")
    model = create_dr_model_with_augmentation(
        input_shape=(224, 224, 3),
        num_classes=5,
        dropout_rate=0.3,
        use_cbam=True
    )
    
    # Compile model
    print("Compiling model...")
    model = compile_model(model, learning_rate=learning_rate)
    
    # Print model summary
    print("\nModel Summary:")
    print(get_model_summary(model))
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Train the model
    print("\nStarting training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_results = model.evaluate(test_ds, verbose=1)
    test_loss, test_accuracy, test_auc = test_results[0], test_results[1], test_results[2]
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test AUC: {test_auc:.4f}")
    
    # Save the model
    model.save(model_save_path)
    print(f"\nModel saved to: {model_save_path}")
    
    return history


def load_dataset_from_directory(
    data_dir: str,
    image_size = (224, 224),
    batch_size: int = 32
):
    """
    Load dataset from directory structure.
    Expected structure:
    data_dir/
        class_0/
            image1.png
            image2.png
        class_1/
            image1.png
        ...
    
    Args:
        data_dir: Path to dataset directory
        image_size: Target image size
        batch_size: Batch size
        
    Returns:
        train_ds, validation_ds, test_ds
    """
    
    # Load images from directory
    train_ds = keras.preprocessing.image_dataset_from_directory(
        data_dir,
        seed=123,
        image_size=image_size,
        batch_size=batch_size,
        validation_split=0.3,
        subset="training"
    )
    
    validation_ds = keras.preprocessing.image_dataset_from_directory(
        data_dir,
        seed=123,
        image_size=image_size,
        batch_size=batch_size,
        validation_split=0.3,
        subset="validation"
    )
    
    # Normalize datasets
    normalization_layer = keras.layers.Rescaling(1./255)
    train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
    validation_ds = validation_ds.map(lambda x, y: (normalization_layer(x), y))
    
    return train_ds, validation_ds


def freeze_base_model(model: keras.Model, freeze: bool = True):
    """
    Freeze or unfreeze base model layers.
    
    Args:
        model: Keras model
        freeze: Whether to freeze layers
    """
    base_model = model.layers[1]  # EfficientNet layer
    base_model.trainable = not freeze
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DR detection model")
    parser.add_argument(
        "--data-dir",
        default="../dataset",
        help="Path to dataset directory"
    )
    parser.add_argument(
        "--model-save-path",
        default="models/dr_model.h5",
        help="Path to save trained model"
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate")
    
    args = parser.parse_args()
    
    train_model(
        data_dir=args.data_dir,
        model_save_path=args.model_save_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )
