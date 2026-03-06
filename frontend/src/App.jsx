import React, { useState, useEffect } from 'react';
import { BrowserRouter as Router, Routes, Route, Link } from 'react-router-dom';
import { Activity, Info, Menu, X } from 'lucide-react';
import PredictionPage from './pages/PredictionPage';
import InfoPage from './pages/InfoPage';
import './index.css';

/**
 * Navigation Component
 */
const Navigation = () => {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <nav className="bg-white border-b border-gray-200 sticky top-0 z-50">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex justify-between items-center h-16">
          {/* Logo */}
          <Link to="/" className="flex items-center gap-2 hover:opacity-80 transition">
            <Activity className="text-blue-600" size={28} />
            <span className="font-bold text-gray-900 hidden sm:inline">DR Detection</span>
          </Link>

          {/* Desktop Navigation */}
          <div className="hidden md:flex items-center gap-8">
            <Link 
              to="/" 
              className="text-gray-700 hover:text-blue-600 transition font-medium"
            >
              Detection
            </Link>
            <Link 
              to="/info" 
              className="text-gray-700 hover:text-blue-600 transition font-medium"
            >
              Information
            </Link>
          </div>

          {/* Mobile Menu Button */}
          <button
            onClick={() => setIsOpen(!isOpen)}
            className="md:hidden text-gray-700 hover:text-blue-600"
          >
            {isOpen ? <X size={24} /> : <Menu size={24} />}
          </button>
        </div>

        {/* Mobile Navigation */}
        {isOpen && (
          <div className="md:hidden pb-4 border-t border-gray-200">
            <Link
              to="/"
              className="block py-2 text-gray-700 hover:text-blue-600 transition font-medium"
              onClick={() => setIsOpen(false)}
            >
              Detection
            </Link>
            <Link
              to="/info"
              className="block py-2 text-gray-700 hover:text-blue-600 transition font-medium"
              onClick={() => setIsOpen(false)}
            >
              Information
            </Link>
          </div>
        )}
      </div>
    </nav>
  );
};

/**
 * Footer Component
 */
const Footer = () => {
  return (
    <footer className="bg-gray-900 text-white py-8 mt-16">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-8 mb-8">
          <div>
            <h3 className="font-semibold text-lg mb-4">About</h3>
            <p className="text-gray-400 text-sm">
              AI-powered diabetic retinopathy detection system for early screening
              and diagnosis assistance.
            </p>
          </div>

          <div>
            <h3 className="font-semibold text-lg mb-4">Disclaimer</h3>
            <p className="text-gray-400 text-sm">
              This system is for screening purposes only. A qualified ophthalmologist
              should review all results before any clinical decision is made.
            </p>
          </div>

          <div>
            <h3 className="font-semibold text-lg mb-4">Technology</h3>
            <p className="text-gray-400 text-sm">
              Built with React, FastAPI, TensorFlow, and powered by EfficientNet-B3
              with CBAM attention mechanism.
            </p>
          </div>
        </div>

        <div className="border-t border-gray-800 pt-8 text-center text-gray-400 text-sm">
          <p>&copy; 2024 Diabetic Retinopathy Detection System. All rights reserved.</p>
        </div>
      </div>
    </footer>
  );
};

/**
 * App Component
 * Main application component with routing
 */
function App() {
  return (
    <Router>
      <div className="flex flex-col min-h-screen">
        <Navigation />
        
        <main className="flex-1">
          <Routes>
            <Route path="/" element={<PredictionPage />} />
            <Route path="/info" element={<InfoPage />} />
          </Routes>
        </main>

        <Footer />
      </div>
    </Router>
  );
}

export default App;
