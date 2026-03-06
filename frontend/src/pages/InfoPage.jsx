import React, { useEffect, useState } from 'react';
import { AlertCircle, CheckCircle2 } from 'lucide-react';
import { getHealth, getModelInfo, getClasses } from '../services/api';
import { ErrorAlert } from '../components/Alert';

/**
 * InfoPage Component
 * Display system information and API status
 */
export const InfoPage = () => {
  const [health, setHealth] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [classes, setClasses] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    const fetchInfo = async () => {
      try {
        const [healthRes, modelRes, classesRes] = await Promise.all([
          getHealth(),
          getModelInfo(),
          getClasses()
        ]);
        
        setHealth(healthRes);
        setModelInfo(modelRes);
        setClasses(classesRes);
      } catch (err) {
        setError('Failed to load system information');
        console.error('Error fetching info:', err);
      } finally {
        setLoading(false);
      }
    };

    fetchInfo();
  }, []);

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white border-b border-gray-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
          <h1 className="text-3xl font-bold text-gray-900">System Information</h1>
          <p className="text-gray-600">View system status and configuration</p>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {error && <ErrorAlert message={error} />}

        {!loading && (
          <div className="space-y-8">
            {/* Health Status */}
            {health && (
              <div className="bg-white rounded-lg p-6 border border-gray-200">
                <h2 className="text-2xl font-semibold text-gray-900 mb-4">
                  API Health Status
                </h2>
                <div className="space-y-3">
                  <div className="flex items-center gap-3">
                    <CheckCircle2 className="text-green-600" size={24} />
                    <span className="text-lg text-gray-700">
                      API Status: <span className="font-semibold">{health.status}</span>
                    </span>
                  </div>
                  <div className="flex items-center gap-3">
                    {health.model_loaded ? (
                      <CheckCircle2 className="text-green-600" size={24} />
                    ) : (
                      <AlertCircle className="text-red-600" size={24} />
                    )}
                    <span className="text-lg text-gray-700">
                      Model: <span className="font-semibold">
                        {health.model_loaded ? 'Loaded' : 'Not Loaded'}
                      </span>
                    </span>
                  </div>
                  <div className="flex items-center gap-3">
                    {health.preprocessor_loaded ? (
                      <CheckCircle2 className="text-green-600" size={24} />
                    ) : (
                      <AlertCircle className="text-red-600" size={24} />
                    )}
                    <span className="text-lg text-gray-700">
                      Preprocessor: <span className="font-semibold">
                        {health.preprocessor_loaded ? 'Ready' : 'Not Ready'}
                      </span>
                    </span>
                  </div>
                  <div className="flex items-center gap-3">
                    {health.gradcam_loaded ? (
                      <CheckCircle2 className="text-green-600" size={24} />
                    ) : (
                      <AlertCircle className="text-yellow-600" size={24} />
                    )}
                    <span className="text-lg text-gray-700">
                      Grad-CAM: <span className="font-semibold">
                        {health.gradcam_loaded ? 'Ready' : 'Not Available'}
                      </span>
                    </span>
                  </div>
                </div>
              </div>
            )}

            {/* Model Information */}
            {modelInfo && (
              <div className="bg-white rounded-lg p-6 border border-gray-200">
                <h2 className="text-2xl font-semibold text-gray-900 mb-4">
                  Model Information
                </h2>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div>
                    <p className="text-sm text-gray-600">Model Name</p>
                    <p className="text-lg font-semibold text-gray-900">
                      {modelInfo.model_name}
                    </p>
                  </div>
                  <div>
                    <p className="text-sm text-gray-600">Backbone</p>
                    <p className="text-lg font-semibold text-gray-900">
                      {modelInfo.backbone}
                    </p>
                  </div>
                  <div>
                    <p className="text-sm text-gray-600">Number of Classes</p>
                    <p className="text-lg font-semibold text-gray-900">
                      {modelInfo.num_classes}
                    </p>
                  </div>
                  <div>
                    <p className="text-sm text-gray-600">Input Shape</p>
                    <p className="text-lg font-semibold text-gray-900">
                      {modelInfo.input_shape.join(' × ')}
                    </p>
                  </div>
                  <div>
                    <p className="text-sm text-gray-600">Architecture</p>
                    <p className="text-lg font-semibold text-gray-900">
                      {modelInfo.architecture}
                    </p>
                  </div>
                  <div>
                    <p className="text-sm text-gray-600">Framework</p>
                    <p className="text-lg font-semibold text-gray-900">
                      {modelInfo.framework}
                    </p>
                  </div>
                </div>
              </div>
            )}

            {/* Classification Classes */}
            {classes && (
              <div className="bg-white rounded-lg p-6 border border-gray-200">
                <h2 className="text-2xl font-semibold text-gray-900 mb-4">
                  Diabetic Retinopathy Classification
                </h2>
                <div className="space-y-4">
                  {Object.entries(classes.classes).map(([key, classInfo]) => (
                    <div 
                      key={key}
                      className="border-l-4 pl-4 py-2"
                      style={{ borderColor: classInfo.color }}
                    >
                      <p className="font-semibold text-gray-900">
                        Class {key}: {classInfo.name}
                      </p>
                      <p className="text-sm text-gray-600 mt-1">
                        Severity: {classInfo.severity}
                      </p>
                      {classes.full_descriptions && (
                        <p className="text-sm text-gray-500 mt-2">
                          {classes.full_descriptions[key]}
                        </p>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {loading && (
          <div className="flex justify-center items-center py-12">
            <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600" />
          </div>
        )}
      </main>
    </div>
  );
};

export default InfoPage;
