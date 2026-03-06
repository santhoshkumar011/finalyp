"""
Training script using MobileNetV2 - better for medical imaging.
"""

import os
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from pathlib import Path
import cv2

# Import model utilities
from app.utils.preprocessing import ImagePreprocessor


def create_mobilenet_dr_model(input_shape=(224, 224, 3), num_classes=5):
    """Create MobileNetV2 model for DR detection."""
    base_model = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model
    base_model.trainable = False
    
    # Build model
    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(256, activation='relu')(x)
    x = keras.layers.Dropout(0.4)(x)
    x = keras.layers.Dense(128, activation='relu')(x)
    x = keras.layers.Dropout(0.2)(x)
    outputs = keras.layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs)
    return model


def train_model(
    data_dir: str = "../dataset",
    model_save_path: str = "models/dr_model_mobilenet.h5",
    epochs: int = 100,
    batch_size: int = 16
):
    """Train MobileNetV2 model for DR detection."""
    
    print("=" * 80)
    print("Training MobileNetV2 for Diabetic Retinopathy Detection")
    print("=" * 80)
    
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    # Check dataset
    csv_path = os.path.join(data_dir, "train.csv")
    images_dir = os.path.join(data_dir, "train_images")
    
    if not os.path.exists(csv_path):
        print(f"CSV not found: {csv_path}")
        return
    
    if not os.path.exists(images_dir):
        print(f"Images dir not found: {images_dir}")
        return
    
    # Read CSV
    df = pd.read_csv(csv_path)
    
    # Create file paths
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
        file_paths, label_values, test_size=0.25, random_state=42
    )
    X_val_paths, X_test_paths, y_val, y_test = train_test_split(
        X_temp_paths, y_temp, test_size=0.4, random_state=42
    )
    
    # Load and preprocess images
    def load_image(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_png(img, channels=3)
        img = tf.image.resize(img, (224, 224))
        img = img / 255.0
        label = tf.one_hot(label, 5)
        return img, label
    
    # Create datasets
    train_ds = tf.data.Dataset.from_tensor_slices((X_train_paths, y_train))
    val_ds = tf.data.Dataset.from_tensor_slices((X_val_paths, y_val))
    test_ds = tf.data.Dataset.from_tensor_slices((X_test_paths, y_test))
    
    # Augmentation for training
    train_ds = train_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.shuffle(buffer_size=1000)
    train_ds = train_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    val_ds = val_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    print(f"Training samples: {len(X_train_paths)}")
    print(f"Validation samples: {len(X_val_paths)}")
    print(f"Test samples: {len(X_test_paths)}")
    
    # Create model
    print("\nCreating MobileNetV2 model...")
    model = create_mobilenet_dr_model(
        input_shape=(224, 224, 3),
        num_classes=5
    )
    
    # Compile
    print("Compiling model...")
    optimizer = keras.optimizers.Adam(learning_rate=1e-3)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc')]
    )
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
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
    
    # Train
    print("\nStarting training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    print("\nEvaluating on test set...")
    test_results = model.evaluate(test_ds, verbose=1)
    print(f"Test Loss: {test_results[0]:.4f}")
    print(f"Test Accuracy: {test_results[1]:.4f}")
    print(f"Test AUC: {test_results[2]:.4f}")
    
    # Save
    model.save(model_save_path)
    print(f"\nModel saved to: {model_save_path}")
    
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MobileNetV2 DR detection model")
    parser.add_argument("--data-dir", default="../dataset", help="Path to dataset")
    parser.add_argument("--model-save-path", default="models/dr_model_mobilenet.h5", help="Where to save model")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    
    args = parser.parse_args()
    
    train_model(
        data_dir=args.data_dir,
        model_save_path=args.model_save_path,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
