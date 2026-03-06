# API Examples

Complete examples for using the Diabetic Retinopathy Detection API.

## Table of Contents
1. [Python Examples](#python-examples)
2. [JavaScript/Node.js Examples](#javascriptnodejs-examples)
3. [cURL Examples](#curl-examples)
4. [Response Examples](#response-examples)

## Python Examples

### Basic Prediction

```python
import requests

BASE_URL = "http://localhost:8000"

# Read image file
with open("retinal_image.jpg", "rb") as f:
    files = {'file': f}
    response = requests.post(f"{BASE_URL}/predict", files=files)

# Parse result
result = response.json()
print(f"Prediction: {result['prediction']['class_name']}")
print(f"Confidence: {result['prediction']['confidence_percentage']}")
print(f"Description: {result['description']}")
```

### Prediction with Grad-CAM

```python
import requests
import base64
from PIL import Image
from io import BytesIO

BASE_URL = "http://localhost:8000"

# Make prediction with Grad-CAM
with open("retinal_image.jpg", "rb") as f:
    files = {'file': f}
    response = requests.post(f"{BASE_URL}/predict-with-gradcam", files=files)

result = response.json()

# Save Grad-CAM heatmap
heatmap_base64 = result['gradcam_heatmap']
heatmap_bytes = base64.b64decode(heatmap_base64)
heatmap_image = Image.open(BytesIO(heatmap_bytes))
heatmap_image.save("gradcam_heatmap.png")

print("Heatmap saved as gradcam_heatmap.png")
```

### Batch Prediction

```python
import requests
from pathlib import Path

BASE_URL = "http://localhost:8000"
image_dir = Path("retinal_images")

# Get all images
image_files = list(image_dir.glob("*.jpg"))

# Prepare files
files = []
for img_path in image_files:
    with open(img_path, "rb") as f:
        files.append(('files', (img_path.name, f.read())))

# Send batch request
response = requests.post(f"{BASE_URL}/batch-predict", files=files)
results = response.json()

# Process results
for result in results['results']:
    print(f"{result['filename']}: {result['prediction']['class_name']}")
```

### Complete Analysis Script

```python
import requests
import json
from datetime import datetime
from typing import Dict

class DRAnalyzer:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
    
    def check_health(self) -> Dict:
        """Check API health status"""
        response = requests.get(f"{self.base_url}/health")
        return response.json()
    
    def predict_image(self, image_path: str, with_gradcam: bool = False) -> Dict:
        """
        Predict DR from image
        
        Args:
            image_path: Path to retinal image
            with_gradcam: Include Grad-CAM visualization
            
        Returns:
            Prediction result dictionary
        """
        endpoint = "predict-with-gradcam" if with_gradcam else "predict"
        
        with open(image_path, "rb") as f:
            files = {'file': f}
            response = requests.post(
                f"{self.base_url}/{endpoint}",
                files=files
            )
        
        return response.json()
    
    def analyze_directory(self, directory: str) -> Dict:
        """Analyze all images in directory"""
        from pathlib import Path
        
        results = []
        for image_file in Path(directory).glob("*.jpg"):
            try:
                result = self.predict_image(str(image_file))
                results.append({
                    "filename": image_file.name,
                    "prediction": result['prediction'],
                    "timestamp": datetime.now().isoformat()
                })
            except Exception as e:
                results.append({
                    "filename": image_file.name,
                    "error": str(e)
                })
        
        return results
    
    def save_report(self, results: list, output_file: str):
        """Save analysis results to JSON"""
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Report saved to {output_file}")

# Usage
analyzer = DRAnalyzer()

# Check health
health = analyzer.check_health()
print(f"API Status: {health['status']}")

# Analyze single image
result = analyzer.predict_image("retinal_image.jpg", with_gradcam=True)
print(f"\nPrediction: {result['prediction']['class_name']}")
print(f"Confidence: {result['prediction']['confidence_percentage']}")

# Analyze directory
results = analyzer.analyze_directory("images/")
analyzer.save_report(results, "analysis_results.json")
```

## JavaScript/Node.js Examples

### Basic Prediction (Node.js)

```javascript
const axios = require('axios');
const fs = require('fs');

const baseURL = 'http://localhost:8000';

async function predictImage(imagePath) {
  try {
    const imageStream = fs.createReadStream(imagePath);
    const formData = new FormData();
    formData.append('file', imageStream);
    
    const response = await axios.post(`${baseURL}/predict`, formData, {
      headers: formData.getHeaders()
    });
    
    return response.data;
  } catch (error) {
    console.error('Error:', error.message);
    throw error;
  }
}

// Usage
predictImage('retinal_image.jpg')
  .then(result => {
    console.log(`Prediction: ${result.prediction.class_name}`);
    console.log(`Confidence: ${result.prediction.confidence_percentage}`);
  })
  .catch(error => console.error(error));
```

### React Hook Example

```javascript
import { useState } from 'react';
import axios from 'axios';

function useDRPrediction() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  
  const predict = async (imageFile, includeGradCAM = true) => {
    setLoading(true);
    setError(null);
    
    try {
      const formData = new FormData();
      formData.append('file', imageFile);
      
      const endpoint = includeGradCAM 
        ? '/predict-with-gradcam' 
        : '/predict';
      
      const response = await axios.post(
        `http://localhost:8000${endpoint}`,
        formData,
        {
          headers: { 'Content-Type': 'multipart/form-data' }
        }
      );
      
      setResult(response.data);
      return response.data;
    } catch (err) {
      const errorMsg = err.response?.data?.detail || err.message;
      setError(errorMsg);
      throw err;
    } finally {
      setLoading(false);
    }
  };
  
  return { predict, result, loading, error };
}

// Usage in component
export function PredictionComponent() {
  const { predict, result, loading, error } = useDRPrediction();
  
  const handleUpload = async (event) => {
    const file = event.target.files[0];
    if (file) {
      try {
        const prediction = await predict(file, true);
        console.log('Prediction:', prediction.prediction.class_name);
      } catch (err) {
        console.error('Prediction failed:', err);
      }
    }
  };
  
  return (
    <div>
      <input type="file" onChange={handleUpload} />
      {loading && <p>Analyzing...</p>}
      {error && <p>Error: {error}</p>}
      {result && (
        <div>
          <p>Prediction: {result.prediction.class_name}</p>
          <p>Confidence: {result.prediction.confidence_percentage}</p>
        </div>
      )}
    </div>
  );
}
```

### Batch Processing (Node.js)

```javascript
const axios = require('axios');
const fs = require('fs');
const FormData = require('form-data');

async function batchPredict(imagePaths) {
  const baseURL = 'http://localhost:8000';
  
  try {
    const form = new FormData();
    
    for (const imagePath of imagePaths) {
      form.append('files', fs.createReadStream(imagePath));
    }
    
    const response = await axios.post(
      `${baseURL}/batch-predict`,
      form,
      { headers: form.getHeaders() }
    );
    
    return response.data.results;
  } catch (error) {
    console.error('Batch prediction error:', error.message);
    throw error;
  }
}

// Usage
const images = [
  'image1.jpg',
  'image2.jpg',
  'image3.jpg'
];

batchPredict(images)
  .then(results => {
    results.forEach(r => {
      console.log(`${r.filename}: ${r.prediction.class_name}`);
    });
  })
  .catch(error => console.error(error));
```

## cURL Examples

### Basic Prediction

```bash
curl -X POST \
  -F "file=@retinal_image.jpg" \
  http://localhost:8000/predict
```

### Prediction with Grad-CAM

```bash
curl -X POST \
  -F "file=@retinal_image.jpg" \
  http://localhost:8000/predict-with-gradcam \
  -o result.json
```

### Save Grad-CAM Image

```bash
# Get prediction and extract base64 heatmap
curl -s -X POST \
  -F "file=@retinal_image.jpg" \
  http://localhost:8000/predict-with-gradcam | \
  jq -r '.gradcam_heatmap' | \
  base64 -d > heatmap.png
```

### Health Check

```bash
curl http://localhost:8000/health
```

### Get Classification Info

```bash
curl http://localhost:8000/classes | jq .
```

### Get Model Information

```bash
curl http://localhost:8000/model-info | jq .
```

### Batch Prediction

```bash
curl -X POST \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg" \
  -F "files=@image3.jpg" \
  http://localhost:8000/batch-predict
```

## Response Examples

### Successful Prediction Response

```json
{
  "prediction": {
    "class_id": 0,
    "class_name": "No Diabetic Retinopathy",
    "stage": "No DR",
    "severity": "None",
    "confidence": 0.9532,
    "confidence_percentage": "95.32%"
  },
  "probabilities": {
    "No Diabetic Retinopathy": 0.9532,
    "Mild": 0.0312,
    "Moderate": 0.0109,
    "Severe": 0.0041,
    "Proliferative DR": 0.0006
  },
  "description": "No signs of diabetic retinopathy detected",
  "color_code": "#00ff00"
}
```

### With Grad-CAM Response

```json
{
  "prediction": { ... },
  "probabilities": { ... },
  "description": "...",
  "color_code": "#00ff00",
  "gradcam_heatmap": "iVBORw0KGgoAAAANSUhEUgAAAOEAAADhCAYAA..."
}
```

### Batch Prediction Response

```json
{
  "results": [
    {
      "filename": "image1.jpg",
      "prediction": {
        "class_id": 0,
        "class_name": "No Diabetic Retinopathy",
        "confidence": 0.95,
        "confidence_percentage": "95.00%"
      },
      "status": "success"
    },
    {
      "filename": "image2.jpg",
      "prediction": {
        "class_id": 2,
        "class_name": "Moderate",
        "confidence": 0.87,
        "confidence_percentage": "87.00%"
      },
      "status": "success"
    },
    {
      "filename": "image3.jpg",
      "status": "error",
      "error": "Invalid image format"
    }
  ]
}
```

### Error Response

```json
{
  "detail": "Error processing image: File format not supported"
}
```

HTTP Status: 400

### Health Check Response

```json
{
  "status": "healthy",
  "model_loaded": true,
  "preprocessor_loaded": true,
  "gradcam_loaded": true
}
```

HTTP Status: 200

---

**For more information, see [README.md](../README.md)**
