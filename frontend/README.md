# Frontend Documentation

## Overview

React + Vite frontend for the Diabetic Retinopathy Detection system. Modern, responsive web interface with real-time predictions and Grad-CAM visualizations.

## Tech Stack

- **Framework**: React 18
- **Build Tool**: Vite
- **Styling**: Tailwind CSS
- **HTTP Client**: Axios
- **Routing**: React Router v6
- **Icons**: Lucide React

## Project Structure

```
src/
├── components/
│   ├── ImageUploader.jsx          # Image selection with drag-drop
│   ├── PredictionResult.jsx        # Results display
│   ├── GradCAMVisualization.jsx    # Heatmap visualization
│   ├── PredictionHistory.jsx       # Prediction history
│   └── Alert.jsx                   # Alert components
├── pages/
│   ├── PredictionPage.jsx          # Main prediction interface
│   └── InfoPage.jsx                # System information
├── services/
│   └── api.js                      # API client configuration
├── App.jsx                         # Main app component
├── main.jsx                        # Entry point
└── index.css                       # Tailwind CSS + custom styles
```

## Setup

### Prerequisites
- Node.js 16+
- npm or yarn

### Installation

1. **Install dependencies**:
```bash
npm install
```

2. **Configure API URL**:

Edit `.env.local`:
```
VITE_API_URL=http://localhost:8000
```

### Running Development Server

```bash
npm run dev
```

Access at `http://localhost:5173`

### Building for Production

```bash
npm run build
```

Output in `dist/` directory

### Preview Production Build

```bash
npm run preview
```

## Component Documentation

### ImageUploader.jsx

**Props**:
- `onImageSelect` (function) - Called when image is selected
- `disabled` (boolean) - Disable upload when processing

**Features**:
- Drag-and-drop support
- File type validation
- Size limit validation (10MB)
- Image preview
- Clear button

**Example**:
```jsx
<ImageUploader 
  onImageSelect={handleImageSelect}
  disabled={loading}
/>
```

### PredictionResult.jsx

**Props**:
- `prediction` (object) - Prediction result from API
- `isLoading` (boolean) - Loading state

**Displays**:
- Confidence scores
- Probability distribution chart
- Clinical recommendations
- Severity color coding

**Example**:
```jsx
<PredictionResult 
  prediction={prediction}
  isLoading={false}
/>
```

### GradCAMVisualization.jsx

**Props**:
- `heatmapBase64` (string) - Base64 encoded heatmap image
- `isLoading` (boolean) - Loading state

**Displays**:
- Heatmap visualization
- Interpretation guide
- Model attention areas

**Example**:
```jsx
<GradCAMVisualization 
  heatmapBase64={prediction.gradcam_heatmap}
  isLoading={false}
/>
```

### PredictionHistory.jsx

**Props**:
- `predictions` (array) - Array of prediction objects
- `onClear` (function) - Clear history callback

**Features**:
- Expandable history items
- JSON download
- Clear history
- Timestamp tracking

**Example**:
```jsx
<PredictionHistory 
  predictions={history}
  onClear={handleClearHistory}
/>
```

### Alert Components

**LoadingSpinner**:
```jsx
<LoadingSpinner message="Processing..." />
```

**ErrorAlert**:
```jsx
<ErrorAlert 
  message="Error message"
  onDismiss={() => setError(null)}
/>
```

**SuccessAlert**:
```jsx
<SuccessAlert message="Success!" />
```

## API Service

### services/api.js

**Configuration**:
```javascript
const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';
```

**Available Functions**:

```javascript
// Single image prediction
const result = await predictImage(imageFile);

// Prediction with Grad-CAM
const result = await predictWithGradCAM(imageFile);

// Multiple images
const results = await batchPredict(imageFiles);

// Get health status
const health = await getHealth();

// Get classification classes
const classes = await getClasses();

// Get model info
const info = await getModelInfo();
```

## Pages

### PredictionPage.jsx

Main application page with:
- Image upload interface
- Real-time prediction
- Result display
- Prediction history sidebar
- Informational cards

**State Management**:
```javascript
const [selectedImage, setSelectedImage] = useState(null);
const [prediction, setPrediction] = useState(null);
const [loading, isLoading] = useState(false);
const [error, setError] = useState(null);
const [history, setHistory] = useState([]);
```

**LocalStorage Integration**:
- Saves prediction history
- Persists across sessions

### InfoPage.jsx

System information and monitoring:
- API health status
- Model configuration
- Classification details
- Severity information

**Features**:
- Real-time health checks
- Model architecture info
- Classification reference

## Styling

### Tailwind CSS

Custom classes in `index.css`:
```css
.btn { /* Button base */ }
.btn-primary { /* Primary button */ }
.btn-secondary { /* Secondary button */ }
.card { /* Card component */ }
.input-field { /* Input field */ }
```

### Responsive Design

Breakpoints:
- Mobile: < 640px
- Tablet: 640px - 1024px
- Desktop: > 1024px

Usage:
```jsx
<div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
  {/* Content */}
</div>
```

## Routing

Routes defined in `App.jsx`:

```javascript
<Routes>
  <Route path="/" element={<PredictionPage />} />
  <Route path="/info" element={<InfoPage />} />
</Routes>
```

## Error Handling

### API Errors

```javascript
try {
  const result = await predictWithGradCAM(imageFile);
  setPrediction(result);
} catch (err) {
  const errorMessage = err.response?.data?.detail || 
                      err.message || 
                      'An error occurred';
  setError(errorMessage);
}
```

### Validation

- File type validation
- File size validation (10MB)
- Empty image validation
- API error handling

## Performance Optimization

### Code Splitting

```javascript
const PredictionPage = React.lazy(() => 
  import('./pages/PredictionPage')
);
```

### Memoization

```javascript
const ImageUploader = React.memo(({ onImageSelect, disabled }) => {
  // Component
});
```

### Image Optimization

- Lazy loading
- Base64 encoding for heatmaps
- Responsive image sizing

## Browser Support

- Chrome 90+
- Firefox 88+
- Safari 14+
- Edge 90+

## Deployment

### Build

```bash
npm run build
```

### Deploy to Vercel

```bash
npm install -g vercel
vercel
```

### Deploy to Netlify

```bash
npm install -g netlify-cli
netlify deploy --prod --dir=dist
```

### Deploy to AWS S3 + CloudFront

```bash
aws s3 sync dist/ s3://my-bucket
```

### Docker

```dockerfile
FROM node:18-alpine as build

WORKDIR /app
COPY package*.json ./
RUN npm install

COPY . .
RUN npm run build

FROM nginx:alpine
COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
```

Build and run:
```bash
docker build -t dr-detection-frontend .
docker run -p 3000:80 dr-detection-frontend
```

## Environment Variables

Create `.env.local`:

```
VITE_API_URL=http://localhost:8000
VITE_APP_TITLE=DR Detection
VITE_DEBUG=false
```

Access in code:
```javascript
const apiUrl = import.meta.env.VITE_API_URL;
```

## Features

### Drag-and-Drop Upload
Users can drag retinal images directly into the upload area

### Real-time Predictions
Instant classification with confidence scores

### Grad-CAM Visualization
See which areas influenced the prediction

### Prediction History
Track all previous predictions with expandable details

### Responsive Design
Works seamlessly on desktop, tablet, and mobile

### Medical Dashboard
Clean, professional UI suitable for medical use

### Batch Processing
Process multiple images in one request

### Local Storage
Predictions saved in browser for offline access

## Testing

### Unit Tests (example with Vitest)

```javascript
import { expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import ImageUploader from '../components/ImageUploader';

it('renders upload component', () => {
  render(<ImageUploader onImageSelect={() => {}} />);
  expect(screen.getByText(/drag and drop/i)).toBeInTheDocument();
});
```

### E2E Tests (Cypress example)

```javascript
describe('DR Detection App', () => {
  it('uploads image and gets prediction', () => {
    cy.visit('http://localhost:5173');
    cy.get('input[type="file"]').attachFile('sample.jpg');
    cy.contains('Analyze Image').click();
    cy.contains('Confidence').should('be.visible');
  });
});
```

## Troubleshooting

### API Connection Issues
- Check backend is running on correct port
- Verify `VITE_API_URL` in `.env.local`
- Check browser console for CORS errors

### Long Loading Times
- Check network tab in browser DevTools
- Verify image size (should be < 10MB)
- Check backend performance

### Missing Grad-CAM Visualization
- Backend might not have Grad-CAM initialized
- Check `/health` endpoint
- Verify model layer name matches

### Memory Issues
- Clear browser cache
- Check for memory leaks in DevTools
- Reduce number of stored predictions

## Contributing

1. Create feature branch
2. Follow React best practices
3. Add comments for complex logic
4. Test on mobile devices
5. Ensure responsive design
6. Submit pull request

## Dependencies

See `package.json` for complete list. Key dependencies:

- react: 18.2.0
- axios: 1.6.0
- react-router-dom: 6.20.0
- tailwindcss: 3.4.0
- lucide-react: 0.294.0

---

For more information, see the main [README.md](../README.md)
