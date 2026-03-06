import axios from 'axios';

// API base URL
const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

// Create axios instance
const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  }
});

// Error handling interceptor
apiClient.interceptors.response.use(
  response => response,
  error => {
    console.error('API Error:', error.message);
    return Promise.reject(error);
  }
);

/**
 * Predict diabetic retinopathy from image
 * @param {File} imageFile - Image file to predict
 * @returns {Promise} - Prediction result
 */
export const predictImage = async (imageFile) => {
  try {
    const formData = new FormData();
    formData.append('file', imageFile);
    
    const response = await apiClient.post('/predict', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      }
    });
    
    return response.data;
  } catch (error) {
    console.error('Error predicting image:', error);
    throw error;
  }
};

/**
 * Predict with Grad-CAM visualization
 * @param {File} imageFile - Image file to predict
 * @returns {Promise} - Prediction result with Grad-CAM heatmap
 */
export const predictWithGradCAM = async (imageFile) => {
  try {
    const formData = new FormData();
    formData.append('file', imageFile);
    
    const response = await apiClient.post('/predict-with-gradcam', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      }
    });
    
    return response.data;
  } catch (error) {
    console.error('Error predicting with Grad-CAM:', error);
    throw error;
  }
};

/**
 * Batch predict multiple images
 * @param {File[]} imageFiles - Array of image files
 * @returns {Promise} - Array of prediction results
 */
export const batchPredict = async (imageFiles) => {
  try {
    const formData = new FormData();
    imageFiles.forEach(file => {
      formData.append('files', file);
    });
    
    const response = await apiClient.post('/batch-predict', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      }
    });
    
    return response.data;
  } catch (error) {
    console.error('Error batch predicting:', error);
    throw error;
  }
};

/**
 * Get health status
 * @returns {Promise} - Health status
 */
export const getHealth = async () => {
  try {
    const response = await apiClient.get('/health');
    return response.data;
  } catch (error) {
    console.error('Error getting health status:', error);
    throw error;
  }
};

/**
 * Get available DR classes
 * @returns {Promise} - Available classes
 */
export const getClasses = async () => {
  try {
    const response = await apiClient.get('/classes');
    return response.data;
  } catch (error) {
    console.error('Error getting classes:', error);
    throw error;
  }
};

/**
 * Get model information
 * @returns {Promise} - Model info
 */
export const getModelInfo = async () => {
  try {
    const response = await apiClient.get('/model-info');
    return response.data;
  } catch (error) {
    console.error('Error getting model info:', error);
    throw error;
  }
};

export default apiClient;
