import React from 'react';
import { AlertCircle, CheckCircle, AlertTriangle, Activity } from 'lucide-react';

/**
 * PredictionResult Component
 * Displays prediction results with severity colors and information
 */
export const PredictionResult = ({ prediction, isLoading = false }) => {
  if (!prediction) return null;

  const severityColors = {
    0: { bg: 'bg-green-100', text: 'text-green-800', icon: CheckCircle, name: 'No DR' },
    1: { bg: 'bg-yellow-100', text: 'text-yellow-800', icon: AlertCircle, name: 'Mild' },
    2: { bg: 'bg-orange-100', text: 'text-orange-800', icon: AlertTriangle, name: 'Moderate' },
    3: { bg: 'bg-red-100', text: 'text-red-800', icon: AlertTriangle, name: 'Severe' },
    4: { bg: 'bg-red-200', text: 'text-red-900', icon: AlertCircle, name: 'Proliferative' }
  };

  const severity = prediction.prediction || 0;
  const colors = severityColors[severity] || severityColors[0];
  const IconComponent = colors.icon;

  return (
    <div className="w-full space-y-6">
      {/* Main Result Card */}
      <div className={`rounded-lg p-8 ${colors.bg}`}>
        <div className="flex items-center gap-4 mb-4">
          <IconComponent size={40} className={colors.text} />
          <div>
            <h3 className={`text-2xl font-bold ${colors.text}`}>
              {colors.name}
            </h3>
            <p className={`text-sm ${colors.text}`}>
              {prediction.class_name}
            </p>
          </div>
        </div>
        <p className={`${colors.text} font-semibold text-lg`}>
          Confidence: {prediction.confidence ? (prediction.confidence * 100).toFixed(2) + '%' : 'N/A'}
        </p>
      </div>

      {/* Description */}
      {prediction.description && (
        <div className="bg-white rounded-lg p-6 border border-gray-200">
          <h4 className="font-semibold text-gray-900 mb-2">Description</h4>
          <p className="text-gray-700">{prediction.description}</p>
        </div>
      )}

      {/* Probability Distribution */}
      {prediction.probabilities && (
        <div className="bg-white rounded-lg p-6 border border-gray-200">
          <h4 className="font-semibold text-gray-900 mb-4">Probability Distribution</h4>
          <div className="space-y-3">
            {Object.entries(prediction.probabilities).map(([classId, prob]) => {
              const classNames = {
                '0': 'No DR',
                '1': 'Mild',
                '2': 'Moderate', 
                '3': 'Severe',
                '4': 'Proliferative'
              };
              const probValue = typeof prob === 'string' ? parseFloat(prob) : prob;
              return (
                <div key={classId}>
                  <div className="flex justify-between items-center mb-1">
                    <span className="text-sm font-medium text-gray-700">{classNames[classId] || classId}</span>
                    <span className="text-sm font-semibold text-gray-900">
                      {(probValue * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div className="w-full bg-gray-200 rounded-full h-2">
                    <div
                      className="bg-blue-600 h-2 rounded-full transition-all duration-500"
                      style={{ width: `${probValue * 100}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Recommendations */}
      <div className="bg-blue-50 rounded-lg p-6 border border-blue-200">
        <h4 className="font-semibold text-blue-900 mb-2">Recommendations</h4>
        <ul className="list-disc list-inside text-blue-800 space-y-1 text-sm">
          <li>This prediction should be reviewed by a qualified ophthalmologist</li>
          <li>Use this system as a screening tool, not as a diagnostic tool</li>
          <li>Further clinical evaluation is recommended</li>
          <li>Regular eye check-ups are important for diabetes management</li>
        </ul>
      </div>
    </div>
  );
};

export default PredictionResult;
