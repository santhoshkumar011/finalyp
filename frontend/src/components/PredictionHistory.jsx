import React, { useState } from 'react';
import { Trash2, Download } from 'lucide-react';

/**
 * PredictionHistory Component
 * Displays history of previous predictions
 */
export const PredictionHistory = ({ predictions = [], onClear }) => {
  const [expandedId, setExpandedId] = useState(null);

  const toggleExpand = (id) => {
    setExpandedId(expandedId === id ? null : id);
  };

  const downloadPrediction = (prediction) => {
    const data = JSON.stringify(prediction, null, 2);
    const blob = new Blob([data], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `prediction_${new Date().getTime()}.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  if (predictions.length === 0) {
    return (
      <div className="bg-white rounded-lg p-6 border border-gray-200 text-center">
        <p className="text-gray-500">No predictions yet. Upload an image to get started.</p>
      </div>
    );
  }

  return (
    <div className="w-full">
      <div className="flex justify-between items-center mb-4">
        <h3 className="text-xl font-semibold text-gray-900">
          Prediction History ({predictions.length})
        </h3>
        {predictions.length > 0 && (
          <button
            onClick={onClear}
            className="flex items-center gap-2 px-4 py-2 text-red-600 hover:bg-red-50 rounded-lg transition"
          >
            <Trash2 size={18} />
            Clear History
          </button>
        )}
      </div>

      <div className="space-y-3">
        {predictions.map((prediction, index) => (
          <div
            key={index}
            className="bg-white rounded-lg border border-gray-200 overflow-hidden"
          >
            <div
              onClick={() => toggleExpand(index)}
              className="p-4 hover:bg-gray-50 cursor-pointer flex justify-between items-center"
            >
              <div className="flex-1">
                <p className="font-semibold text-gray-900">
                  {prediction.prediction?.class_name}
                </p>
                <p className="text-sm text-gray-500">
                  {new Date(prediction.timestamp).toLocaleString()}
                </p>
              </div>
              <div className="text-right">
                <p className="font-semibold text-gray-900">
                  {prediction.prediction?.confidence_percentage}
                </p>
                <p className="text-sm text-gray-500">confidence</p>
              </div>
            </div>

            {expandedId === index && (
              <div className="border-t border-gray-200 bg-gray-50 p-4">
                <div className="space-y-2 mb-4">
                  <p className="text-sm text-gray-700">
                    <span className="font-semibold">Stage:</span>{' '}
                    {prediction.prediction?.stage}
                  </p>
                  <p className="text-sm text-gray-700">
                    <span className="font-semibold">Type:</span>{' '}
                    {prediction.prediction?.class_name}
                  </p>
                  <p className="text-sm text-gray-700">
                    <span className="font-semibold">Description:</span>{' '}
                    {prediction.description}
                  </p>
                </div>
                <button
                  onClick={() => downloadPrediction(prediction)}
                  className="flex items-center gap-2 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition"
                >
                  <Download size={18} />
                  Download Details
                </button>
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
};

export default PredictionHistory;
