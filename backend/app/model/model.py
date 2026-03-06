"""
Model architecture for diabetic retinopathy detection.
Uses EfficientNet-B3 backbone with CBAM attention modules.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from app.model.cbam import CBAM
from typing import Tuple


def create_dr_model(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 5,
    dropout_rate: float = 0.3,
    use_cbam: bool = True
) -> Model:
    """
    Create diabetic retinopathy classification model.
    
    Args:
        input_shape: Input image shape (height, width, channels)
        num_classes: Number of DR classes (5: No, Mild, Moderate, Severe, Proliferative)
        dropout_rate: Dropout rate for regularization
        use_cbam: Whether to use CBAM attention modules
        
    Returns:
        Keras model
    """
    # Load EfficientNet-B3 pretrained on ImageNet
    base_model = keras.applications.EfficientNetB3(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Build the model
    inputs = keras.Input(shape=input_shape)
    
    # Base model
    x = base_model(inputs, training=False)
    
    # Add CBAM attention modules if enabled
    if use_cbam:
        x = CBAM(channels=x.shape[-1], reduction_ratio=16)(x)
    
    # Global average pooling
    x = layers.GlobalAveragePooling2D()(x)
    
    # Dense layers with dropout
    x = layers.Dense(512, activation='relu', name='dense_1')(x)
    x = layers.Dropout(dropout_rate)(x)
    
    x = layers.Dense(256, activation='relu', name='dense_2')(x)
    x = layers.Dropout(dropout_rate)(x)
    
    # Output layer with softmax for 5 classes
    outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(x)
    
    # Create model
    model = Model(inputs=inputs, outputs=outputs)
    
    return model


def create_dr_model_with_augmentation(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 5,
    dropout_rate: float = 0.3,
    use_cbam: bool = True
) -> Model:
    """
    Create DR model with data augmentation layers.
    
    Args:
        input_shape: Input image shape
        num_classes: Number of DR classes
        dropout_rate: Dropout rate
        use_cbam: Whether to use CBAM
        
    Returns:
        Keras model with augmentation
    """
    # Load EfficientNet-B3
    base_model = keras.applications.EfficientNetB3(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False
    
    # Build model with augmentation
    inputs = keras.Input(shape=input_shape)
    
    # Data augmentation layers
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomFlip("vertical")(x)
    x = layers.RandomRotation(0.2)(x)
    x = layers.RandomZoom(0.2)(x)
    
    # Base model
    x = base_model(x, training=False)
    
    # CBAM attention
    if use_cbam:
        x = CBAM(channels=x.shape[-1], reduction_ratio=16)(x)
    
    # Classification head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu', name='dense_1')(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(256, activation='relu', name='dense_2')(x)
    x = layers.Dropout(dropout_rate)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    
    return model


def compile_model(model: Model, learning_rate: float = 1e-3) -> Model:
    """
    Compile the model with optimizer and loss function.
    
    Args:
        model: Keras model to compile
        learning_rate: Learning rate for Adam optimizer
        
    Returns:
        Compiled model
    """
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc')]
    )
    
    return model


def get_model_summary(model: Model) -> str:
    """
    Get model summary as string.
    
    Args:
        model: Keras model
        
    Returns:
        Model summary string
    """
    import io
    import contextlib
    
    f = io.StringIO()
    with contextlib.redirect_stdout(f):
        model.summary()
    return f.getvalue()


# DR classification classes
DR_CLASSES = {
    0: "No Diabetic Retinopathy",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR"
}

DR_SEVERITY_COLORS = {
    0: "#00ff00",  # Green - No DR
    1: "#ffff00",  # Yellow - Mild
    2: "#ff8800",  # Orange - Moderate
    3: "#ff4400",  # Dark Orange - Severe
    4: "#ff0000"   # Red - Proliferative
}

DR_DESCRIPTIONS = {
    0: "No signs of diabetic retinopathy detected",
    1: "Mild non-proliferative DR with microaneurysms",
    2: "Moderate non-proliferative DR with more microaneurysms",
    3: "Severe non-proliferative DR with venous beading",
    4: "Proliferative DR with signs of neovascularization"
}
