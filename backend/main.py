"""
FastAPI backend for diabetic retinopathy detection.
Serves ML model predictions via REST API.
"""

import os
import uvicorn
import base64
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any
import numpy as np
import cv2
import tensorflow as tf
from app.model.cbam import CBAM
from app.model.gradcam import GradCAM, image_to_bytes, bytes_to_base64
from app.model.model import DR_CLASSES, DR_SEVERITY_COLORS, DR_DESCRIPTIONS
from app.utils.preprocessing import ImagePreprocessor
from tensorflow import keras
import io
from PIL import Image


class PredictionResponse(BaseModel):
    prediction: int
    confidence: float
    class_name: str
    description: str
    color: str
    probabilities: Dict[str, float]


class ExplainabilityData(BaseModel):
    model_config = {"protected_namespaces": ()}
    key_features: str
    model_focus: str
    confidence_comparison: str
    clinical_insights: str


class PredictionWithGradCAMResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    prediction: int
    confidence: float
    class_name: str
    description: str
    color: str
    probabilities: Dict[str, float]
    heatmap_base64: str
    explainability: ExplainabilityData


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    status: str
    model_loaded: bool
    model_path: str


class ModelInfoResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_name: str
    input_shape: list
    num_classes: int
    classes: Dict[int, str]
    severity_colors: Dict[int, str]


app = FastAPI(
    title="Diabetic Retinopathy Detection API",
    description="AI-powered diabetic retinopathy detection from retinal images",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
preprocessor = None
gradcam_instance = None  # single shared instance, built once at startup


def load_model():
    global model, preprocessor, gradcam_instance

    model_path = "models/dr_model_mobilenet.h5"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = keras.models.load_model(model_path)
    preprocessor = ImagePreprocessor()
    print(f"Model loaded from {model_path}")
    print(f"  Input:  {model.input_shape}")
    print(f"  Output: {model.output_shape}")

    # Pick best layer for DR: mid-level 14x14 layers highlight lesions better
    # than out_relu (7x7) which focuses on global texture/darkness.
    CANDIDATE_LAYERS = [
        "block_13_depthwise_relu",  # 7x7, strong semantic DR features
        "block_12_add",             # 14x14, good spatial + semantic balance
        "block_11_add",             # 14x14
        "block_10_expand_relu",     # 14x14
        "out_relu",                 # 7x7 fallback
    ]
    inner_m = None
    for _l in model.layers:
        if hasattr(_l, "layers") and "mobilenet" in _l.name.lower():
            inner_m = _l
            break
    chosen_layer = "out_relu"
    if inner_m:
        for candidate in CANDIDATE_LAYERS:
            try:
                inner_m.get_layer(candidate)
                chosen_layer = candidate
                print(f"[GradCAM] Selected layer: '{chosen_layer}'")
                break
            except Exception:
                continue
    try:
        gradcam_instance = GradCAM(model, layer_name=chosen_layer)
        print("[GradCAM] Instance created successfully.")
    except Exception as e:
        print(f"[GradCAM] WARNING: Could not create instance: {e}")
        gradcam_instance = None


@app.on_event("startup")
async def startup_event():
    try:
        load_model()
    except Exception as e:
        print(f"Warning: Could not load model on startup: {e}")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    model_loaded = model is not None
    return HealthResponse(
        status="healthy" if model_loaded else "unhealthy",
        model_loaded=model_loaded,
        model_path="models/dr_model_mobilenet.h5" if model_loaded else "Not found"
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        image_array = np.array(image)
        processed = preprocessor.preprocess_without_batch(image_array)
        processed_batch = np.expand_dims(processed, axis=0)
        predictions = model.predict(processed_batch, verbose=0)[0]
        predicted_class = int(np.argmax(predictions))
        confidence = float(predictions[predicted_class])
        probabilities = {str(i): float(p) for i, p in enumerate(predictions)}

        return PredictionResponse(
            prediction=predicted_class,
            confidence=confidence,
            class_name=DR_CLASSES[predicted_class],
            description=DR_DESCRIPTIONS[predicted_class],
            color=DR_SEVERITY_COLORS[predicted_class],
            probabilities=probabilities
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict-with-gradcam", response_model=PredictionWithGradCAMResponse)
async def predict_with_gradcam(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        # ── Read & preprocess ────────────────────────────────────────────────
        contents = await file.read()
        pil_image = Image.open(io.BytesIO(contents)).convert('RGB')

        # Keep a clean uint8 copy for the overlay
        original_resized = np.array(pil_image.resize((224, 224)), dtype=np.uint8)

        image_array = np.array(pil_image)
        processed = preprocessor.preprocess_without_batch(image_array)
        processed_batch = np.expand_dims(processed, axis=0)

        # ── Predict ──────────────────────────────────────────────────────────
        predictions = model.predict(processed_batch, verbose=0)[0]
        predicted_class = int(np.argmax(predictions))
        confidence = float(predictions[predicted_class])
        probabilities = {str(i): float(p) for i, p in enumerate(predictions)}

        print(f"[predict] class={predicted_class} ({DR_CLASSES[predicted_class]})  conf={confidence:.4f}")

        # ── Grad-CAM ─────────────────────────────────────────────────────────
        heatmap_base64 = None

        if gradcam_instance is not None:
            try:
                # compute_gradcam returns a normalized [0,1] heatmap [H, W]
                heatmap = gradcam_instance.compute_gradcam(
                    processed_batch,
                    predicted_class,
                    image_shape=(224, 224)
                )
                print(f"[GradCAM] heatmap min={heatmap.min():.4f} max={heatmap.max():.4f} mean={heatmap.mean():.4f}")

                # Overlay on the ORIGINAL retinal image (not just colormap)
                overlaid = gradcam_instance.overlay_heatmap(
                    original_resized,   # uint8 retinal image
                    heatmap,
                    alpha=0.45
                )

                # Encode overlaid image to base64
                img_bytes = image_to_bytes(overlaid, fmt="png")
                if img_bytes:
                    heatmap_base64 = bytes_to_base64(img_bytes)

            except Exception as e:
                print(f"[GradCAM] ERROR: {e}")
                import traceback; traceback.print_exc()

        # Fallback: saliency map on input pixels if GradCAM failed
        if heatmap_base64 is None:
            print("[GradCAM] Using saliency fallback...")
            inp = tf.Variable(processed_batch, dtype=tf.float32)
            with tf.GradientTape() as tape:
                tape.watch(inp)
                preds_out = model(inp)
                score = preds_out[:, predicted_class]
            grads = tape.gradient(score, inp)
            saliency = np.max(np.abs(grads.numpy()[0]), axis=-1)   # [H, W]
            s_min, s_max = saliency.min(), saliency.max()
            if s_max > s_min:
                saliency = (saliency - s_min) / (s_max - s_min)
            saliency = cv2.GaussianBlur(saliency.astype(np.float32), (0, 0), sigmaX=3)
            saliency = cv2.resize(saliency, (224, 224))
            colored = cv2.applyColorMap(np.uint8(255 * saliency), cv2.COLORMAP_JET)
            colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
            overlaid = cv2.addWeighted(original_resized, 0.55, colored_rgb, 0.45, 0)
            _, buf = cv2.imencode(".png", cv2.cvtColor(overlaid, cv2.COLOR_RGB2BGR))
            heatmap_base64 = base64.b64encode(buf).decode("utf-8")

        # ── Explainability text ───────────────────────────────────────────────
        top_3 = sorted(enumerate(predictions), key=lambda x: x[1], reverse=True)[:3]
        explainability_data = ExplainabilityData(
            key_features=f"The model identified critical regions in the retinal image that are characteristic of {DR_CLASSES[predicted_class].lower()}.",
            model_focus="Red/orange regions show where the model focused most. These areas contain important diagnostic features for this DR stage.",
            confidence_comparison=(
                f"Confidence: {confidence*100:.1f}% for {DR_CLASSES[predicted_class]} "
                f"vs {float(top_3[1][1])*100:.1f}% for {DR_CLASSES[int(top_3[1][0])]}"
            ),
            clinical_insights=DR_DESCRIPTIONS[predicted_class]
        )

        return PredictionWithGradCAMResponse(
            prediction=predicted_class,
            confidence=confidence,
            class_name=DR_CLASSES[predicted_class],
            description=DR_DESCRIPTIONS[predicted_class],
            color=DR_SEVERITY_COLORS[predicted_class],
            probabilities=probabilities,
            heatmap_base64=heatmap_base64,
            explainability=explainability_data
        )

    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/")
async def root():
    return {
        "message": "Diabetic Retinopathy Detection API",
        "version": "1.0.0",
        "endpoints": {
            "GET /": "API information",
            "GET /health": "Health check",
            "POST /predict": "Upload image for prediction",
            "POST /predict-with-gradcam": "Upload image for prediction with Grad-CAM"
        }
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)