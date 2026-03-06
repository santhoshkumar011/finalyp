import React, { useState, useRef } from 'react';
import { Upload, X } from 'lucide-react';

/**
 * ImageUploader Component
 * Handles image selection and preview
 */
export const ImageUploader = ({ onImageSelect, disabled = false }) => {
  const [selectedImage, setSelectedImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const fileInputRef = useRef(null);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      // Validate file type
      if (!file.type.startsWith('image/')) {
        alert('Please select a valid image file');
        return;
      }

      // Validate file size (max 10MB)
      if (file.size > 10 * 1024 * 1024) {
        alert('Image size must be less than 10MB');
        return;
      }

      setSelectedImage(file);
      
      // Create preview
      const reader = new FileReader();
      reader.onloadend = () => {
        setPreview(reader.result);
      };
      reader.readAsDataURL(file);
      
      onImageSelect(file);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
      const file = files[0];
      if (file.type.startsWith('image/')) {
        const event = {
          target: { files: [file] }
        };
        handleFileChange(event);
      }
    }
  };

  const handleClear = () => {
    setSelectedImage(null);
    setPreview(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <div className="w-full">
      <div
        onDragOver={handleDragOver}
        onDrop={handleDrop}
        className={`border-2 border-dashed rounded-lg p-8 text-center transition-colors ${
          disabled ? 'bg-gray-100' : 'bg-blue-50 border-blue-300 hover:border-blue-500'
        }`}
      >
        {preview ? (
          <div className="relative">
            <img
              src={preview}
              alt="Preview"
              className="max-w-full max-h-96 mx-auto rounded"
            />
            {!disabled && (
              <button
                onClick={handleClear}
                className="absolute top-2 right-2 bg-red-500 text-white p-2 rounded-full hover:bg-red-600 transition"
              >
                <X size={20} />
              </button>
            )}
          </div>
        ) : (
          <div className="py-8">
            <Upload size={48} className="mx-auto text-blue-500 mb-4" />
            <p className="text-lg font-semibold text-gray-700 mb-2">
              Drag and drop your retinal image here
            </p>
            <p className="text-sm text-gray-500 mb-4">
              or click to browse
            </p>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleFileChange}
              disabled={disabled}
              className="hidden"
              id="image-upload"
            />
            <label
              htmlFor="image-upload"
              className={`inline-block px-6 py-2 rounded-lg font-medium transition-colors ${
                disabled
                  ? 'bg-gray-300 text-gray-600 cursor-not-allowed'
                  : 'bg-blue-600 text-white hover:bg-blue-700 cursor-pointer'
              }`}
            >
              Select Image
            </label>
          </div>
        )}
        <p className="text-xs text-gray-500 mt-4">
          Supported formats: PNG, JPG, JPEG | Max size: 10MB
        </p>
      </div>
    </div>
  );
};

export default ImageUploader;
