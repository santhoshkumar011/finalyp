# Installation & Running Guide

Complete step-by-step instructions for setting up and running the Diabetic Retinopathy Detection system.

## Prerequisites

### System Requirements
- **OS**: Windows, macOS, or Linux
- **RAM**: Minimum 4GB (8GB+ recommended)
- **Disk**: 5GB free space
- **GPU**: NVIDIA GPU (optional, for faster inference)

### Software Requirements

1. **Python 3.9+**
   - Download from: https://www.python.org/
   - Add to PATH during installation

2. **Node.js 16+**
   - Download from: https://nodejs.org/
   - Includes npm package manager

3. **Git** (optional, for cloning repositories)
   - Download from: https://git-scm.com/

## Backend Setup

### Step 1: Navigate to Backend Directory

```bash
cd backend
```

### Step 2: Create Python Virtual Environment

**Windows**:
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux**:
```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` prefix in your terminal.

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- FastAPI 0.104.1
- Uvicorn 0.24.0
- TensorFlow 2.14.0
- OpenCV 4.8.1.78
- NumPy 1.24.3
- Pillow 10.1.0
- And others

Installation takes 10-15 minutes on first run.

### Step 4: Create Models Directory

```bash
mkdir models
```

This directory will store trained models.

### Step 5: Run Backend Server

```bash
python main.py
```

Or using uvicorn directly:

```bash
uvicorn main:app --reload
```

**Expected Output**:
```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Application startup complete
✓ Preprocessor initialized
✓ Model loaded successfully
✓ Grad-CAM initialized
```

**Access Points**:
- API: http://localhost:8000
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### Troubleshooting Backend

**Python not found**:
```bash
# Use python3 instead
python3 main.py
```

**Port already in use**:
```bash
# Use different port
uvicorn main:app --port 8001
```

**TensorFlow/CUDA errors**:
- Ensure TensorFlow matches Python version
- For CPU-only: `pip install tensorflow-cpu`
- For GPU: Install CUDA 11.x and cuDNN

**Model loading warning**:
- Normal on first run - creates dummy model
- Train actual model for production use

## Frontend Setup

### Step 1: Navigate to Frontend Directory

```bash
cd frontend
```

(From the `fyp` directory, or `cd ../frontend` from backend)

### Step 2: Install Dependencies

```bash
npm install
```

This installs:
- React 18.2.0
- Vite 5.0.0
- Tailwind CSS 3.4.0
- Axios 1.6.0
- React Router 6.20.0

Installation takes 3-5 minutes.

### Step 3: Configure API URL

Edit `.env.local`:

```
VITE_API_URL=http://localhost:8000
```

Leave as-is if backend is on same machine on port 8000.

### Step 4: Run Development Server

```bash
npm run dev
```

**Expected Output**:
```
  VITE v5.0.0  ready in 345 ms

  ➜  Local:   http://localhost:5173/
  ➜  press h to show help
```

**Access Points**:
- Application: http://localhost:5173
- HMR (hot reload): Automatic

### Troubleshooting Frontend

**Node/npm not found**:
- Install Node.js from https://nodejs.org/
- Ensure it's in PATH: `npm --version`

**Port 5173 already in use**:
```bash
# Vite will automatically use next available port (5174, etc.)
# Or specify port:
npm run dev -- --port 3000
```

**Dependencies conflict**:
```bash
# Remove node_modules and reinstall
rm -rf node_modules package-lock.json
npm install
```

**API not connecting**:
- Check `.env.local` has correct API URL
- Ensure backend is running on port 8000
- Check browser console for error details

## Running Both Together

### Setup (One-time)

1. Complete backend setup (Steps 1-4)
2. Complete frontend setup (Steps 1-3)

### Running (Each session)

**Terminal 1 - Backend**:
```bash
cd backend
source venv/Scripts/activate  # or venv\Scripts\activate on Windows
python main.py
```

**Terminal 2 - Frontend**:
```bash
cd frontend
npm run dev
```

**Open Browser**:
- Navigate to http://localhost:5173

## Testing the System

### Quick Test

1. **Backend health check**:
```bash
curl http://localhost:8000/health
```

Expected response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "preprocessor_loaded": true,
  "gradcam_loaded": true
}
```

2. **Frontend loads**:
- Open http://localhost:5173
- Should see image upload interface

3. **End-to-end test**:
- Use sample retinal image
- Upload through web interface
- Check for prediction result

### With Sample Image

Create test script `test_prediction.py`:

```python
import requests
import sys

# Check if API is accessible
try:
    response = requests.get('http://localhost:8000/health')
    print("✓ API is accessible")
    print(response.json())
except:
    print("✗ API not accessible")
    sys.exit(1)

# Test with image
try:
    with open('sample_retinal_image.jpg', 'rb') as f:
        response = requests.post(
            'http://localhost:8000/predict',
            files={'file': f}
        )
    print("\n✓ Prediction successful")
    result = response.json()
    print(f"Prediction: {result['prediction']['class_name']}")
    print(f"Confidence: {result['prediction']['confidence_percentage']}")
except FileNotFoundError:
    print("Sample image not found")
except Exception as e:
    print(f"✗ Prediction failed: {e}")
```

Run:
```bash
python test_prediction.py
```

## Production Deployment

### Docker (Recommended)

**Backend Docker**:

1. Create `Dockerfile` in backend directory
2. Build: `docker build -t dr-backend .`
3. Run: `docker run -p 8000:8000 dr-backend`

**Frontend Docker**:

1. Create `Dockerfile` in frontend directory
2. Build: `docker build -t dr-frontend .`
3. Run: `docker run -p 80:80 dr-frontend`

### Cloud Deployment

**AWS**:
```bash
# Backend: AWS Lambda or EC2
# Frontend: S3 + CloudFront
```

**Azure**:
```bash
# Backend: App Service
# Frontend: Static Web Apps
```

**Google Cloud**:
```bash
# Backend: Cloud Run
# Frontend: Firebase Hosting
```

### Environment Configuration

Create `.env` for backend:
```
MODEL_PATH=models/dr_model.h5
CORS_ORIGINS=https://myapp.com
DEBUG=False
```

Create `.env.local` for frontend:
```
VITE_API_URL=https://api.myapp.com
VITE_DEBUG=false
```

## Building for Production

### Backend

```bash
# No build needed for FastAPI
# Just run with production settings
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Frontend

```bash
npm run build
```

Output in `dist/` folder, ready to deploy.

## Verification Checklist

- [ ] Python 3.9+ installed
- [ ] Node.js 16+ installed
- [ ] Backend dependencies installed
- [ ] Frontend dependencies installed
- [ ] Models directory created
- [ ] `.env.local` configured
- [ ] Backend server running (port 8000)
- [ ] Frontend server running (port 5173)
- [ ] Health check passes
- [ ] Web interface loads
- [ ] Can upload images
- [ ] Predictions work

## Getting Help

### Check Logs

**Backend logs**:
```bash
# Terminal running backend shows logs automatically
# Or redirect to file:
python main.py > backend.log 2>&1
```

**Frontend logs**:
```bash
# Browser console: Press F12
# Network tab shows API requests
```

### Common Issues

| Issue | Solution |
|-------|----------|
| Port in use | Change port or kill process using it |
| Module not found | Reinstall dependencies |
| API not connecting | Check VITE_API_URL in .env.local |
| CUDA errors | Use CPU-only TensorFlow |
| Large file upload fails | Check max upload size in FastAPI |

### Debug Mode

**Backend**:
```python
# In main.py
import logging
logging.basicConfig(level=logging.DEBUG)
```

**Frontend**:
```javascript
// In .env.local
VITE_DEBUG=true
```

## Upgrading

### Update Python Packages

```bash
pip install --upgrade -r requirements.txt
```

### Update Node Packages

```bash
npm update
```

## Uninstalling

### Remove Backend

```bash
deactivate  # Exit virtual environment
rm -rf venv backend/
```

### Remove Frontend

```bash
rm -rf node_modules frontend/
```

---

**For more information, see [README.md](../README.md) and [Backend Documentation](../backend/README.md)**
