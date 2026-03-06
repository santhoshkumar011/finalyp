import React, { useState, useEffect } from 'react';
import { Activity } from 'lucide-react';
import ImageUploader from '../components/ImageUploader';
import PredictionResult from '../components/PredictionResult';
import GradCAMVisualization from '../components/GradCAMVisualization';
import PredictionHistory from '../components/PredictionHistory';
import { LoadingSpinner, ErrorAlert } from '../components/Alert';
import { predictWithGradCAM } from '../services/api';

/**
 * PredictionPage Component
 * Main page for DR detection
 */
export const PredictionPage = () => {
  const [selectedImage, setSelectedImage] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, isLoading] = useState(false);
  const [error, setError] = useState(null);
  const [history, setHistory] = useState([]);
  const [showGradCAM, setShowGradCAM] = useState(true);

  // Load history from localStorage on mount
  useEffect(() => {
    const savedHistory = localStorage.getItem('predictionHistory');
    if (savedHistory) {
      try {
        setHistory(JSON.parse(savedHistory));
      } catch (e) {
        console.error('Error loading history:', e);
      }
    }
  }, []);

  // Save history to localStorage
  useEffect(() => {
    localStorage.setItem('predictionHistory', JSON.stringify(history));
  }, [history]);

  const handleImageSelect = (file) => {
    setSelectedImage(file);
    setError(null);
    setPrediction(null);
  };

  const handlePredict = async () => {
    if (!selectedImage) {
      setError('Please select an image');
      return;
    }

    isLoading(true);
    setError(null);
    setPrediction(null);

    try {
      const result = await predictWithGradCAM(selectedImage);
      
      // Add timestamp
      const predictionWithTime = {
        ...result,
        timestamp: new Date().toISOString()
      };
      
      setPrediction(predictionWithTime);
      setHistory([predictionWithTime, ...history]);
    } catch (err) {
      const errorMessage = err.response?.data?.detail || 
                          err.message || 
                          'An error occurred while processing the image';
      setError(errorMessage);
      console.error('Prediction error:', err);
    } finally {
      isLoading(false);
    }
  };

  const handleClearHistory = () => {
    setHistory([]);
    localStorage.removeItem('predictionHistory');
  };

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white border-b border-gray-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
          <div className="flex items-center gap-3 mb-2">
            <Activity className="text-blue-600" size={32} />
            <h1 className="text-3xl font-bold text-gray-900">
              Diabetic Retinopathy Detection
            </h1>
          </div>
          <p className="text-gray-600">
            AI-powered system for early detection and classification of diabetic retinopathy
          </p>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
          {/* Left Column - Upload and Predict */}
          <div className="lg:col-span-2 space-y-6">
            {/* Image Uploader */}
            <div className="bg-white rounded-lg p-6 border border-gray-200">
              <h2 className="text-xl font-semibold text-gray-900 mb-4">
                Upload Retinal Image
              </h2>
              <ImageUploader 
                onImageSelect={handleImageSelect}
                disabled={loading}
              />
            </div>

            {/* Error Alert */}
            {error && (
              <ErrorAlert 
                message={error}
                onDismiss={() => setError(null)}
              />
            )}

            {/* Predict Button */}
            <div className="flex gap-4">
              <button
                onClick={handlePredict}
                disabled={!selectedImage || loading}
                className={`flex-1 px-6 py-3 rounded-lg font-semibold transition-colors text-white ${
                  loading || !selectedImage
                    ? 'bg-gray-400 cursor-not-allowed'
                    : 'bg-blue-600 hover:bg-blue-700'
                }`}
              >
                {loading ? 'Analyzing...' : 'Analyze Image'}
              </button>
            </div>

            {/* Loading Spinner */}
            {loading && (
              <LoadingSpinner message="Analyzing retinal image..." />
            )}

            {/* Prediction Result */}
            {prediction && !loading && (
              <PredictionResult prediction={prediction} />
            )}

            {/* Grad-CAM Visualization */}
            {prediction && prediction.heatmap_base64 && (
              <GradCAMVisualization 
                heatmapBase64={prediction.heatmap_base64}
                explainability={prediction.explainability}
                isLoading={false}
              />
            )}
          </div>

          {/* Right Column - History */}
          <div className="lg:col-span-1">
            <div className="bg-white rounded-lg p-6 border border-gray-200">
              <PredictionHistory 
                predictions={history}
                onClear={handleClearHistory}
              />
            </div>
          </div>
        </div>

        {/* Information Section */}
        <div className="mt-12 grid grid-cols-1 md:grid-cols-3 gap-6">
          <div className="bg-white rounded-lg p-6 border border-gray-200">
            <h3 className="font-semibold text-gray-900 mb-2">About DR</h3>
            <p className="text-sm text-gray-600">
              Diabetic Retinopathy is a complication of diabetes that can lead to vision loss.
              Early detection is crucial for preventing blindness.
            </p>
          </div>

          <div className="bg-white rounded-lg p-6 border border-gray-200">
            <h3 className="font-semibold text-gray-900 mb-2">How It Works</h3>
            <p className="text-sm text-gray-600">
              This system uses AI to analyze retinal images and classify the stage of diabetic
              retinopathy. Results should be reviewed by an ophthalmologist.
            </p>
          </div>

          <div className="bg-white rounded-lg p-6 border border-gray-200">
            <h3 className="font-semibold text-gray-900 mb-2">Disclaimer</h3>
            <p className="text-sm text-gray-600">
              This is a screening tool, not a diagnostic tool. Professional medical evaluation
              is required for diagnosis and treatment.
            </p>
          </div>
        </div>
      </main>
    </div>
  );
};

export default PredictionPage;
