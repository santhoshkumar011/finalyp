import React from 'react';
import { AlertCircle, CheckCircle, Loader } from 'lucide-react';

/**
 * LoadingSpinner Component
 */
export const LoadingSpinner = ({ message = 'Processing...' }) => {
  return (
    <div className="flex flex-col items-center justify-center py-8">
      <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600 mb-4" />
      <p className="text-gray-700 font-medium">{message}</p>
    </div>
  );
};

/**
 * ErrorAlert Component
 */
export const ErrorAlert = ({ message, onDismiss }) => {
  return (
    <div className="bg-red-50 border border-red-300 rounded-lg p-4 flex items-start gap-3">
      <AlertCircle className="text-red-600 flex-shrink-0 mt-0.5" size={20} />
      <div className="flex-1">
        <p className="font-semibold text-red-900">Error</p>
        <p className="text-red-700 text-sm mt-1">{message}</p>
      </div>
      {onDismiss && (
        <button
          onClick={onDismiss}
          className="text-red-600 hover:text-red-900"
        >
          ×
        </button>
      )}
    </div>
  );
};

/**
 * SuccessAlert Component
 */
export const SuccessAlert = ({ message }) => {
  return (
    <div className="bg-green-50 border border-green-300 rounded-lg p-4 flex items-start gap-3">
      <CheckCircle className="text-green-600 flex-shrink-0 mt-0.5" size={20} />
      <div>
        <p className="font-semibold text-green-900">Success</p>
        <p className="text-green-700 text-sm mt-1">{message}</p>
      </div>
    </div>
  );
};

export default { LoadingSpinner, ErrorAlert, SuccessAlert };
