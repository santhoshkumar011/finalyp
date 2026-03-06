# Diabetic Retinopathy Detection System

A complete production-ready full-stack AI application for detecting and classifying diabetic retinopathy from retinal fundus images using deep learning.

## 🎯 Project Overview

This system uses a transfer learning approach with **EfficientNet-B3** backbone enhanced with **CBAM (Convolutional Block Attention Module)** to classify diabetic retinopathy into 5 stages:

- **Class 0**: No Diabetic Retinopathy
- **Class 1**: Mild NPDR
- **Class 2**: Moderate NPDR
- **Class 3**: Severe NPDR
- **Class 4**: Proliferative DR

## 📋 Features

### ✨ Frontend (React)
- **Image Upload**: Drag-and-drop interface with preview
- **Real-time Predictions**: Instant classification results
- **Probability Scores**: View confidence scores for all DR stages
- **Grad-CAM Visualization**: See which areas of the retina influenced the prediction
- **Prediction History**: Track previous predictions with downloadable reports
- **Responsive Design**: Works seamlessly on desktop and mobile
- **Medical Dashboard UI**: Clean, professional interface

### 🔧 Backend API (FastAPI)
- **REST API**: Well-documented endpoints
- **Model Inference**: Fast, optimized predictions
- **Batch Processing**: Support for multiple image predictions
- **Health Checks**: API monitoring endpoints
- **CORS Support**: Easy frontend integration
- **Automatic API Documentation**: Swagger UI and ReDoc

### 🧠 Machine Learning
- **Transfer Learning**: EfficientNet-B3 pretrained on ImageNet
- **Attention Mechanism**: CBAM for focusing on important regions
- **Grad-CAM**: Explainability through gradient-weighted class activation maps
- **Data Augmentation**: Improves model robustness
- **Early Stopping**: Prevents overfitting during training

## 🏗️ Project Structure

```
fyp/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── model/
│   │   │   ├── __init__.py
│   │   │   ├── model.py          # EfficientNet-B3 architecture
│   │   │   ├── cbam.py           # CBAM attention modules
│   │   │   ├── gradcam.py        # Grad-CAM explainability
│   │   │   └── train.py          # Training script
│   │   └── utils/
│   │       ├── __init__.py
│   │       └── preprocessing.py  # Image preprocessing
│   ├── main.py                   # FastAPI server
│   └── requirements.txt          # Python dependencies
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── ImageUploader.jsx       # Image selection
│   │   │   ├── PredictionResult.jsx    # Results display
│   │   │   ├── GradCAMVisualization.jsx # Heatmap display
│   │   │   ├── PredictionHistory.jsx   # History management
│   │   │   └── Alert.jsx               # Alert components
│   │   ├── pages/
│   │   │   ├── PredictionPage.jsx      # Main prediction page
│   │   │   └── InfoPage.jsx            # System information
│   │   ├── services/
│   │   │   └── api.js                  # API client
│   │   ├── App.jsx                     # Main app component
│   │   ├── main.jsx                    # Entry point
│   │   └── index.css                   # Tailwind CSS
│   ├── package.json                    # Dependencies
│   ├── vite.config.js                  # Vite configuration
│   ├── tailwind.config.js              # Tailwind config
│   ├── postcss.config.js               # PostCSS config
│   ├── index.html                      # HTML template
│   └── .env.local                      # Environment variables
│
├── dataset/                            # Training data
├── models/                             # Trained models
└── README.md                           # This file
```

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Node.js 16+
- npm or yarn

### Backend Setup

1. **Navigate to backend directory**:
```bash
cd backend
```

2. **Create Python virtual environment**:
```bash
python -m venv venv
source venv/Scripts/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Run the server**:
```bash
python main.py
```

The API will be available at `http://localhost:8000`

**API Documentation**:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### Frontend Setup

1. **Navigate to frontend directory**:
```bash
cd frontend
```

2. **Install dependencies**:
```bash
npm install
```

3. **Start development server**:
```bash
npm run dev
```

The application will be available at `http://localhost:5173`

### Run Both Simultaneously

Open two terminals:

**Terminal 1** (Backend):
```bash
cd backend
python main.py
```

**Terminal 2** (Frontend):
```bash
cd frontend
npm run dev
```

## 📊 API Endpoints

### Health Check
```
GET /health

Response:
{
  "status": "healthy",
  "model_loaded": true,
  "preprocessor_loaded": true,
  "gradcam_loaded": true
}
```

### Predict (without Grad-CAM)
```
POST /predict
Content-Type: multipart/form-data

Form Data:
  file: <image_file>

Response:
{
  "prediction": {
    "class_id": 0,
    "class_name": "No Diabetic Retinopathy",
    "stage": "No DR",
    "severity": "None",
    "confidence": 0.95,
    "confidence_percentage": "95.00%"
  },
  "probabilities": {
    "No Diabetic Retinopathy": 0.95,
    "Mild": 0.03,
    "Moderate": 0.01,
    "Severe": 0.01,
    "Proliferative DR": 0.00
  },
  "description": "No signs of diabetic retinopathy detected",
  "color_code": "#00ff00"
}
```

### Predict with Grad-CAM
```
POST /predict-with-gradcam
Content-Type: multipart/form-data

Form Data:
  file: <image_file>

Response: (Same as above + gradcam_heatmap)
{
  ...prediction,
  "gradcam_heatmap": "<base64_encoded_image>"
}
```

### Batch Predict
```
POST /batch-predict
Content-Type: multipart/form-data

Form Data:
  files: [<image_file_1>, <image_file_2>, ...]

Response:
{
  "results": [
    {
      "filename": "image1.jpg",
      "prediction": {...},
      "status": "success"
    },
    ...
  ]
}
```

### Get Classification Classes
```
GET /classes

Response:
{
  "classes": {
    "0": {"name": "No DR", "severity": "None", "color": "#00ff00"},
    "1": {"name": "Mild NPDR", "severity": "Mild", "color": "#ffff00"},
    "2": {"name": "Moderate NPDR", "severity": "Moderate", "color": "#ff8800"},
    "3": {"name": "Severe NPDR", "severity": "Severe", "color": "#ff4400"},
    "4": {"name": "Proliferative DR", "severity": "Critical", "color": "#ff0000"}
  },
  "full_descriptions": {...}
}
```

### Get Model Information
```
GET /model-info

Response:
{
  "model_name": "EfficientNet-B3 with CBAM",
  "num_classes": 5,
  "input_shape": [224, 224, 3],
  "architecture": "Transfer Learning + CBAM Attention",
  "backbone": "EfficientNet-B3 (pretrained on ImageNet)",
  "framework": "TensorFlow/Keras"
}
```

## 🧠 Model Architecture

### EfficientNet-B3
- Pretrained on ImageNet
- Efficient architecture with compound scaling
- 384×384 input resolution (reduced to 224×224 for efficiency)

### CBAM Module
```
Input → Channel Attention → Spatial Attention → Output
```

### Classification Head
```
Global Average Pool → Dense(512) → Dropout → Dense(256) → Dropout → Dense(5, softmax)
```

## 📚 Training

To train the model with your dataset:

1. **Prepare Dataset**:
   - Organize images in the APTOS 2019 format
   - Download from: [Kaggle APTOS 2019](https://www.kaggle.com/c/aptos2019-blindness-detection/data)
   - Or provide your own dataset

2. **Update Training Script**:
   - Edit `backend/app/model/train.py`
   - Implement dataset loading function
   - Adjust hyperparameters as needed

3. **Run Training**:
```bash
cd backend
python -m app.model.train --epochs 50 --batch-size 32 --learning-rate 0.001
```

## 🔍 Grad-CAM Visualization

The Grad-CAM visualization shows which regions of the retinal image the model focused on when making its prediction:

- **Red/Orange**: High influence on prediction
- **Yellow**: Medium influence
- **Green**: Low influence

This helps ophthalmologists understand the model's decisions and verify its reasoning.

## 📦 Dependencies

### Backend
- fastapi==0.104.1
- tensorflow==2.14.0
- numpy==1.24.3
- pillow==10.1.0
- opencv-python==4.8.1.78

### Frontend
- react==18.2.0
- react-dom==18.2.0
- axios==1.6.0
- react-router-dom==6.20.0
- tailwindcss==3.4.0

## 🌐 Deployment

### Docker (Backend)
```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Deploy to Cloud

**AWS**:
- Backend: AWS Lambda + API Gateway (or EC2)
- Frontend: S3 + CloudFront

**Azure**:
- Backend: Azure App Service / Container Instances
- Frontend: Azure Static Web Apps

**Google Cloud**:
- Backend: Cloud Run
- Frontend: Firebase Hosting

## 🔒 Security

- CORS is configured for frontend integration
- Input validation for image uploads
- File size limits (10MB)
- Supported file types validation
- Error handling with informative messages

## 📝 Example Usage

### Python (Requests)
```python
import requests

# Predict
with open('retinal_image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/predict',
        files={'file': f}
    )
    result = response.json()
    print(f"Prediction: {result['prediction']['class_name']}")
    print(f"Confidence: {result['prediction']['confidence_percentage']}")
```

### JavaScript (Axios)
```javascript
import { predictWithGradCAM } from './services/api';

const imageFile = document.getElementById('file-input').files[0];
const result = await predictWithGradCAM(imageFile);

console.log(result.prediction.class_name);
console.log(result.gradcam_heatmap); // Base64 image
```

### cURL
```bash
curl -X POST \
  -F "file=@retinal_image.jpg" \
  http://localhost:8000/predict
```

## ⚠️ Important Disclaimer

**THIS SYSTEM IS A SCREENING AND RESEARCH TOOL ONLY**

- Not approved for clinical diagnostics
- Results must be reviewed by qualified ophthalmologists
- Should not be used as the sole basis for clinical decisions
- Always perform comprehensive clinical evaluation
- For medical use, follow local regulations and conduct clinical trials

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## 📄 License

This project is provided for educational and research purposes.

## 📞 Support

For issues and questions:
- Check the API documentation at `/docs`
- Review error messages carefully
- Ensure both frontend and backend are running
- Check backend logs for errors

## 🎓 Academic Reference

This project implements concepts from:

1. **EfficientNet**: Tan & Le (2019) - "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"
2. **CBAM**: Woo et al. (2018) - "CBAM: Convolutional Block Attention Module"
3. **Grad-CAM**: Selvaraju et al. (2016) - "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization"

## 🚀 Next Steps

1. Download and prepare the APTOS 2019 dataset
2. Train the model with your data
3. Deploy to production using Docker
4. Integrate with hospital systems (with proper compliance)
5. Conduct clinical validation studies

---

**Built with ❤️ for diabetic retinopathy screening**
