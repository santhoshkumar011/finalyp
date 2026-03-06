import React from 'react';
import { Brain, Eye, Zap, AlertCircle } from 'lucide-react';

/**
 * GradCAMVisualization Component
 * Displays Grad-CAM heatmap with detailed explainability insights
 */
export const GradCAMVisualization = ({ 
  heatmapBase64, 
  explainability = null,
  isLoading = false 
}) => {
  if (!heatmapBase64 && !isLoading) return null;

  return (
    <div className="w-full space-y-6">
      {/* Main Heatmap Visualization */}
      <div className="bg-white rounded-lg p-6 border border-gray-200">
        <div className="flex items-center gap-3 mb-4">
          <Brain className="text-blue-600" size={24} />
          <h4 className="text-lg font-semibold text-gray-900">
            Explainable AI - Model Focus Analysis
          </h4>
        </div>
        
        {isLoading ? (
          <div className="flex items-center justify-center h-96">
            <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600" />
          </div>
        ) : (
          <div className="space-y-4">
            {/* Heatmap Image */}
            <div className="flex flex-col items-center bg-gray-50 rounded-lg p-4">
              <img
                src={`data:image/png;base64,${heatmapBase64}`}
                alt="Grad-CAM Heatmap"
                className="max-w-full max-h-96 rounded border-2 border-gray-300"
              />
              
              {/* Color Legend */}
              <div className="mt-6 w-full max-w-md">
                <p className="text-sm font-medium text-gray-700 mb-3 text-center">Heat Intensity Legend</p>
                <div className="flex items-center justify-between text-xs text-gray-600">
                  <span>Low Influence</span>
                  <div className="flex-1 mx-3 h-4 rounded" 
                       style={{
                         background: 'linear-gradient(to right, #0000ff, #00ffff, #ffff00, #ff0000)'
                       }}>
                  </div>
                  <span>High Influence</span>
                </div>
              </div>
            </div>

            {/* Interpretation Text */}
            <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
              <p className="text-sm text-gray-700">
                <strong className="text-blue-900">What You're Seeing:</strong> {explainability?.model_focus || 
                  "The heatmap shows which regions of the retinal image influenced the model's decision most strongly."}
              </p>
            </div>
          </div>
        )}
      </div>

      {/* Explainability Insights */}
      {explainability && !isLoading && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {/* Key Features */}
          <div className="bg-gradient-to-br from-blue-50 to-indigo-50 rounded-lg p-5 border border-blue-200">
            <div className="flex items-start gap-3">
              <Eye className="text-blue-600 flex-shrink-0 mt-1" size={20} />
              <div>
                <h5 className="font-semibold text-blue-900 mb-2">Features Detected</h5>
                <p className="text-sm text-blue-800">
                  {explainability.key_features}
                </p>
              </div>
            </div>
          </div>

          {/* Model Confidence */}
          <div className="bg-gradient-to-br from-green-50 to-emerald-50 rounded-lg p-5 border border-green-200">
            <div className="flex items-start gap-3">
              <Zap className="text-green-600 flex-shrink-0 mt-1" size={20} />
              <div>
                <h5 className="font-semibold text-green-900 mb-2">Prediction Strength</h5>
                <p className="text-sm text-green-800">
                  {explainability.confidence_comparison}
                </p>
              </div>
            </div>
          </div>

          {/* Clinical Insights */}
          <div className="md:col-span-2 bg-gradient-to-br from-purple-50 to-pink-50 rounded-lg p-5 border border-purple-200">
            <div className="flex items-start gap-3">
              <AlertCircle className="text-purple-600 flex-shrink-0 mt-1" size={20} />
              <div>
                <h5 className="font-semibold text-purple-900 mb-2">Clinical Interpretation</h5>
                <p className="text-sm text-purple-800">
                  {explainability.clinical_insights}
                </p>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Information Box */}
      <div className="bg-gray-50 rounded-lg p-4 border border-gray-200">
        <p className="text-xs text-gray-600 leading-relaxed">
          <strong>Note:</strong> This visualization uses Gradient-weighted Class Activation Mapping (Grad-CAM) to show which parts 
          of the retinal image influenced the AI model's decision. Red/orange indicates high influence on the prediction, 
          while blue/green indicates low influence. This helps explain the model's reasoning process in a human-interpretable way.
        </p>
      </div>
    </div>
  );
};

export default GradCAMVisualization;
