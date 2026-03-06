# Backend Documentation

## Overview

The backend is a FastAPI server that handles image preprocessing, model inference, and API requests.

## Architecture

```
main.py (FastAPI Server)
  ├── Model Loading
  │   └── app/model/model.py (EfficientNet-B3 + CBAM)
  ├── Image Preprocessing
  │   └── app/utils/preprocessing.py
  ├── Grad-CAM Visualization
  │   └── app/model/gradcam.py
  └── API Endpoints
      ├── /predict
      ├── /predict-with-gradcam
      ├── /batch-predict
      ├── /health
      ├── /classes
      └── /model-info
```

## Setup

### Requirements
- Python 3.9+
- TensorFlow 2.14+
- FastAPI 0.104+
- CUDA/cuDNN (optional, for GPU acceleration)

### Installation

1. **Create virtual environment**:
```bash
python -m venv venv
source venv/Scripts/activate  # Windows: venv\Scripts\activate
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

### Running the Server

```bash
# Development mode
python main.py

# Or using uvicorn directly
uvicorn main:app --reload

# Production mode
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

## Module Details

### model.py
**EfficientNet-B3 with CBAM Attention**

Key functions:
- `create_dr_model()` - Create base model
- `create_dr_model_with_augmentation()` - Model with data augmentation
- `compile_model()` - Compile with optimizer and loss

### cbam.py
**Convolutional Block Attention Module**

Components:
- `ChannelAttention` - Channel-wise attention
- `SpatialAttention` - Spatial-wise attention
- `CBAM` - Combined attention

### gradcam.py
**Gradient-weighted Class Activation Mapping**

Classes:
- `GradCAM` - Main Grad-CAM implementation
  - `compute_gradcam()` - Generate heatmap
  - `overlay_heatmap()` - Blend with original
  - `generate_heatmap_image()` - Complete visualization

### preprocessing.py
**Image Preprocessing**

Classes:
- `ImagePreprocessor` - Complete preprocessing pipeline
  - `load_image_from_bytes()` - From uploaded file
  - `load_image_from_path()` - From file system
  - `resize_image()` - To 224×224
  - `normalize_image()` - ImageNet normalization
  - `preprocess()` - Complete pipeline

Functions:
- `apply_clahe()` - Medical image enhancement
- `get_circle_mask()` - Remove vignette from fundus images

## API Endpoints

### GET /health
**Check API and model status**

Response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "preprocessor_loaded": true,
  "gradcam_loaded": true
}
```

### POST /predict
**Predict DR without visualization**

Request:
```
multipart/form-data
file: <image>
```

Response:
```json
{
  "prediction": {
    "class_id": 0,
    "class_name": "No Diabetic Retinopathy",
    "stage": "No DR",
    "severity": "None",
    "confidence": 0.95,
    "confidence_percentage": "95.00%"
  },
  "probabilities": {...},
  "description": "...",
  "color_code": "#00ff00"
}
```

### POST /predict-with-gradcam
**Predict with Grad-CAM heatmap**

Response includes:
```json
{
  ...prediction,
  "gradcam_heatmap": "<base64_string>"
}
```

### POST /batch-predict
**Process multiple images**

Request:
```
multipart/form-data
files: [file1, file2, ...]
```

Response:
```json
{
  "results": [
    {
      "filename": "image1.jpg",
      "prediction": {...},
      "status": "success"
    }
  ]
}
```

### GET /classes
**Get DR classification info**

### GET /model-info
**Get model configuration**

### GET /
**Root endpoint with available endpoints**

## Configuration

### Model Parameters

Edit in `app/model/model.py`:
```python
input_shape = (224, 224, 3)
num_classes = 5
dropout_rate = 0.3
use_cbam = True
```

### API Parameters

Edit in `main.py`:
```python
CORS_ORIGINS = ["*"]  # Restrict to specific origins in production
MODEL_PATH = "models/dr_model.h5"
```

## Performance

### Inference Time
- **Without Grad-CAM**: ~0.5-1.0 seconds
- **With Grad-CAM**: ~1.5-2.0 seconds

### Memory Requirements
- **Model**: ~45 MB
- **RAM**: ~2 GB minimum

### GPU Acceleration
For faster inference, ensure TensorFlow is compiled with GPU support:

```bash
# Check GPU availability
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

## Error Handling

Common errors and solutions:

**Model not found**
```
Warning: Model not found at models/dr_model.h5
```
Solution: Train the model or provide a path to existing model

**CUDA errors**
```
Could not load dynamic library 'cudart64_110.dll'
```
Solution: Install CUDA/cuDNN or use CPU-only mode

**Memory error**
```
ResourceExhaustedError: OOM when allocating tensor
```
Solution: Reduce batch size or image resolution

## Logging

Enable detailed logging:

```python
import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)
```

## Testing

Create `test_api.py`:

```python
import requests

BASE_URL = "http://localhost:8000"

# Test health
response = requests.get(f"{BASE_URL}/health")
print(response.json())

# Test prediction
with open("sample_image.jpg", "rb") as f:
    response = requests.post(
        f"{BASE_URL}/predict",
        files={"file": f}
    )
    print(response.json())
```

Run:
```bash
python test_api.py
```

## Production Deployment

### Docker

```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t dr-detection-backend .
docker run -p 8000:8000 dr-detection-backend
```

### Environment Variables

Create `.env`:
```
MODEL_PATH=models/dr_model.h5
CORS_ORIGINS=http://localhost:5173,https://myapp.com
DEBUG=False
```

Load in `main.py`:
```python
from dotenv import load_dotenv
import os

load_dotenv()
MODEL_PATH = os.getenv("MODEL_PATH", "models/dr_model.h5")
```

## Monitoring

### Health Check
Regular health checks ensure model is loaded:
```bash
curl http://localhost:8000/health
```

### Logging Predictions
Track all predictions for monitoring:
```python
import json
from datetime import datetime

def log_prediction(prediction):
    with open("predictions.log", "a") as f:
        f.write(json.dumps({
            "timestamp": datetime.now().isoformat(),
            **prediction
        }) + "\n")
```

## Troubleshooting

### Model not loading
- Check file path
- Verify TensorFlow version compatibility
- Check GPU/CUDA configuration

### Slow inference
- Use GPU acceleration
- Reduce image resolution
- Optimize with TensorFlow Lite

### Memory issues
- Reduce batch size
- Limit image resolution
- Use mixed precision
