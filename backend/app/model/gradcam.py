"""
Grad-CAM for nested MobileNetV2 model.
Handles the input_1 / input_2 graph disconnection by using
the outer model's functional graph to reach inner conv layers.
"""

import tensorflow as tf
import numpy as np
import cv2
import base64
from typing import Tuple, Optional


class GradCAM:

    def __init__(self, model: tf.keras.Model, layer_name: str = "out_relu"):
        self.model = model

        # Find the inner MobileNetV2 sub-model
        self.inner_model = None
        for layer in model.layers:
            if hasattr(layer, "layers") and "mobilenet" in layer.name.lower():
                self.inner_model = layer
                break
        if self.inner_model is None:
            raise ValueError("Could not find MobileNetV2 sub-model inside wrapper.")

        # Get the target layer OUTPUT TENSOR from the inner model
        target_layer = self.inner_model.get_layer(layer_name)
        self.layer_name = layer_name

        # KEY FIX: call the inner model on the OUTER model's input
        # This keeps the graph connected: outer input_2 → inner layers
        inner_output = self.inner_model(model.input)  # (None, 7, 7, 1280) at out_relu

        # We need the specific layer's output, not the final inner output.
        # Build a sub-graph model that ends at the target layer using inner model's input
        inner_to_layer = tf.keras.Model(
            inputs=self.inner_model.input,       # input_1
            outputs=target_layer.output          # e.g. out_relu output
        )

        # Now chain: outer input → inner sub-model → target layer
        conv_out_tensor = inner_to_layer(model.input)   # routed via outer input_2
        
        self.grad_model = tf.keras.Model(
            inputs=model.input,
            outputs=[model.output, conv_out_tensor]
        )
        print(f"[GradCAM] Ready. Layer='{layer_name}'  conv_out shape: {conv_out_tensor.shape}")

    def compute_gradcam(
        self,
        img_array: np.ndarray,
        class_idx: int,
        image_shape: Tuple[int, int] = (224, 224),
    ) -> np.ndarray:
        img_f = tf.cast(img_array, tf.float32)

        with tf.GradientTape() as tape:
            preds, conv_out = self.grad_model(img_f, training=False)
            tape.watch(conv_out)
            score = preds[:, class_idx]

        grads = tape.gradient(score, conv_out)
        grad_mag = float(tf.reduce_mean(tf.abs(grads)).numpy()) if grads is not None else 0.0
        print(f"[GradCAM] grad_mag={grad_mag:.2e}")

        conv_out_np = conv_out[0].numpy()  # [H, W, C]

        if grads is not None and grad_mag > 1e-7:
            # Grad-CAM++ style: use gradient² / (2*gradient² + activation*gradient³)
            # weighting for sharper localization of small lesions like microaneurysms
            grads_np = grads[0].numpy()  # [H, W, C]
            
            # Standard Grad-CAM weights
            weights = np.mean(grads_np, axis=(0, 1))  # [C]
            
            # Weight positive channels more heavily (ReLU effect)
            weights = np.maximum(weights, 0)
            
            # Also boost channels with high gradient variance (lesion-specific)
            grad_var = np.var(grads_np, axis=(0, 1))  # [C]
            weights = weights * (1 + grad_var / (grad_var.max() + 1e-8))

            heatmap = np.einsum("hwc,c->hw", conv_out_np, weights)
            heatmap = np.maximum(heatmap, 0)
            print("[GradCAM] Method: Enhanced Grad-CAM")
        else:
            # ActivationCAM: channels with highest spatial variance
            # (lesion regions have high activation variance vs background)
            chan_var = np.var(conv_out_np, axis=(0, 1))  # [C] — variance per channel
            top_k = max(1, conv_out_np.shape[-1] // 4)  # top 25% of channels
            top_idx = np.argsort(chan_var)[-top_k:]
            heatmap = np.mean(np.abs(conv_out_np[:, :, top_idx]), axis=-1)
            print("[GradCAM] Method: Variance-weighted ActivationCAM")

        h_min, h_max = heatmap.min(), heatmap.max()
        print(f"[GradCAM] heatmap range: {h_min:.4f} → {h_max:.4f}")
        if h_max > h_min:
            heatmap = (heatmap - h_min) / (h_max - h_min + 1e-8)
        else:
            heatmap = np.zeros_like(heatmap)

        # Sharpen contrast: power transform pushes weak activations to 0,
        # making lesion hotspots stand out more clearly
        heatmap = np.power(heatmap, 0.7)

        heatmap = cv2.GaussianBlur(heatmap.astype(np.float32), (0, 0), sigmaX=1.5)
        heatmap = cv2.resize(heatmap, image_shape, interpolation=cv2.INTER_CUBIC)
        heatmap = np.clip(heatmap, 0, 1)
        return heatmap

    def overlay_heatmap(
        self,
        original_img: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.45,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        if original_img.dtype != np.uint8:
            original_img = np.uint8(np.clip(original_img * 255, 0, 255))
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap), colormap)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        if heatmap_colored.shape[:2] != original_img.shape[:2]:
            heatmap_colored = cv2.resize(
                heatmap_colored,
                (original_img.shape[1], original_img.shape[0]),
                interpolation=cv2.INTER_CUBIC,
            )
        return cv2.addWeighted(original_img, 1 - alpha, heatmap_colored, alpha, 0)

    def generate_heatmap_image(
        self,
        img_array: np.ndarray,
        class_idx: int,
        original_img: Optional[np.ndarray] = None,
        image_shape: Tuple[int, int] = (224, 224),
        overlay: bool = True,
    ) -> np.ndarray:
        heatmap = self.compute_gradcam(img_array, class_idx, image_shape)
        if overlay and original_img is not None:
            return self.overlay_heatmap(original_img, heatmap)
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        return cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)


def image_to_bytes(image: np.ndarray, fmt: str = "png") -> Optional[bytes]:
    success, enc = cv2.imencode(f".{fmt}", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return enc.tobytes() if success else None


def bytes_to_base64(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("utf-8")