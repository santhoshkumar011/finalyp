"""
Grad-CAM debugger for NESTED models (model-within-model architecture).
Run: python debug_gradcam.py
"""

print("Script started...")

import sys, os
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

print(f"TensorFlow: {tf.__version__}")

MODEL_PATH = "models/dr_model_mobilenet.h5"
IMAGE_PATH = "../dataset/train_images/000c1434d8d7.png"
IMG_SIZE   = (224, 224)

# ── Load model ───────────────────────────────────────────────────────────────
print("\nLoading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print(f"  Input:  {model.input_shape}")
print(f"  Output: {model.output_shape}")

# ── Print ALL layers including nested sub-models ─────────────────────────────
print("\nFull layer list (including sub-models):")
def print_layers(m, indent=0):
    for layer in m.layers:
        prefix = "  " * indent
        try:
            shape = layer.output_shape
        except Exception:
            shape = "?"
        print(f"{prefix}- {layer.name:<50} {str(shape)}")
        # Recurse into sub-models
        if hasattr(layer, 'layers'):
            print_layers(layer, indent + 1)

print_layers(model)

# ── Find the inner MobileNetV2 sub-model ─────────────────────────────────────
inner_model = None
for layer in model.layers:
    if hasattr(layer, 'layers') and 'mobilenet' in layer.name.lower():
        inner_model = layer
        print(f"\nFound inner model: '{layer.name}'")
        break

if inner_model is None:
    # Try any sub-model
    for layer in model.layers:
        if hasattr(layer, 'layers'):
            inner_model = layer
            print(f"\nFound inner model: '{layer.name}'")
            break

if inner_model is None:
    print("\nERROR: No sub-model found.")
    sys.exit(1)

# ── Load image ────────────────────────────────────────────────────────────────
print("\nLoading image...")
img = Image.open(IMAGE_PATH).convert("RGB").resize(IMG_SIZE)
original_img  = np.array(img, dtype=np.uint8)
img_tensor    = np.expand_dims(original_img.astype(np.float32) / 255.0, 0)

preds      = model.predict(img_tensor, verbose=0)[0]
pred_class = int(np.argmax(preds))
print(f"  Prediction: class={pred_class}  conf={preds[pred_class]:.4f}  all={np.round(preds,3)}")

# ── Build a new model that bypasses the wrapper ───────────────────────────────
# Strategy: use the wrapper's input → inner_model's last conv layer output + wrapper's output
print("\nSearching for best conv layer inside inner model...")

# MobileNetV2 known good layers (penultimate conv blocks)
TARGET_LAYERS = [
    "out_relu",           # last activation before pooling
    "block_16_project_BN",
    "block_16_depthwise_BN",
    "Conv_1_bn",
    "Conv_1",
    "block_15_project_BN",
    "block_14_project_BN",
]

best_layer = None
for name in TARGET_LAYERS:
    try:
        inner_model.get_layer(name)
        best_layer = name
        print(f"  Found: '{name}'")
        break
    except Exception:
        continue

if best_layer is None:
    # Fall back: last conv-like layer in inner model
    for layer in reversed(inner_model.layers):
        try:
            shape = layer.output_shape
            if isinstance(shape, list): shape = shape[0]
            if len(shape) == 4 and shape[1] and shape[1] > 1:
                best_layer = layer.name
                print(f"  Fallback layer: '{best_layer}'  shape={shape}")
                break
        except Exception:
            continue

print(f"\nUsing layer: '{best_layer}'")

# ── Build grad model using wrapper input → [wrapper output, inner conv output] ─
target_layer_output = inner_model.get_layer(best_layer).output

# We need to trace from the wrapper's input through to the target layer
# Build a direct model: wrapper_input → [predictions, target_conv]
grad_model = tf.keras.Model(
    inputs=model.input,
    outputs=[model.output, target_layer_output]
)

# ── Compute Grad-CAM ──────────────────────────────────────────────────────────
print("Computing Grad-CAM...")
img_f = tf.cast(img_tensor, tf.float32)

with tf.GradientTape() as tape:
    preds_out, conv_out = grad_model(img_f, training=False)
    tape.watch(conv_out)
    score = preds_out[:, pred_class]

grads = tape.gradient(score, conv_out)
grad_mag = float(tf.reduce_mean(tf.abs(grads)).numpy()) if grads is not None else 0.0
print(f"  Gradient magnitude: {grad_mag:.2e}")

if grads is not None and grad_mag > 1e-7:
    pooled  = tf.reduce_mean(grads, axis=(0, 1, 2)).numpy()
    heatmap = np.einsum("hwc,c->hw", conv_out[0].numpy(), pooled)
    heatmap = np.maximum(heatmap, 0)
    method  = "Grad-CAM"
else:
    heatmap = np.mean(np.abs(conv_out[0].numpy()), axis=-1)
    method  = "ActivationCAM"

print(f"  Method: {method}")
print(f"  Raw heatmap: min={heatmap.min():.4f}  max={heatmap.max():.4f}")

h_min, h_max = heatmap.min(), heatmap.max()
if h_max > h_min:
    heatmap = (heatmap - h_min) / (h_max - h_min)
else:
    print("  ERROR: Heatmap is still flat — trying pure activation mean")
    heatmap = np.mean(conv_out[0].numpy(), axis=-1)
    heatmap = np.clip(heatmap, 0, None)
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)

heatmap = cv2.GaussianBlur(heatmap.astype(np.float32), (0, 0), sigmaX=2)
heatmap = cv2.resize(heatmap, IMG_SIZE, interpolation=cv2.INTER_CUBIC)
heatmap = np.clip(heatmap, 0, 1)

# ── Save result ───────────────────────────────────────────────────────────────
heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
blended  = cv2.addWeighted(original_img, 0.55, heatmap_colored, 0.45, 0)
combined = np.hstack([original_img, heatmap_colored, blended])
cv2.imwrite("gradcam_result.png", cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
print(f"\n Saved -> gradcam_result.png")
print(f"  [original | heatmap only | blended]")

print(f"\n Fix for your GradCAM class:")
print(f"  inner_model = model.get_layer('{inner_model.name}')")
print(f"  target_layer = inner_model.get_layer('{best_layer}')")
print(f"  grad_model = tf.keras.Model(inputs=model.input, outputs=[model.output, target_layer.output])")
print("\nDone.")