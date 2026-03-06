"""
Image preprocessing utilities for diabetic retinopathy detection.
Handles image loading, resizing, normalization, and augmentation.
"""

import numpy as np
import cv2
from PIL import Image
import io
from typing import Tuple, Union


class ImagePreprocessor:
    """Handles image preprocessing for model inference."""
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        """
        Initialize preprocessor.
        
        Args:
            target_size: Target image size for model input
        """
        self.target_size = target_size
        self.mean = np.array([0.20494957, 0.09175305, 0.11382373])
        self.std = np.array([0.24373055, 0.1464057, 0.17526621])
    
    def load_image_from_bytes(self, image_bytes: bytes) -> np.ndarray:
        """
        Load image from bytes.
        
        Args:
            image_bytes: Image data as bytes
            
        Returns:
            Loaded image as numpy array
        """
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        return np.array(image)
    
    def load_image_from_path(self, image_path: str) -> np.ndarray:
        """
        Load image from file path.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Loaded image as numpy array
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image from {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image
    
    def resize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image to target size.
        
        Args:
            image: Input image
            
        Returns:
            Resized image
        """
        if image.shape[:2] != self.target_size:
            image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)
        return image
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize image to ImageNet mean and std.
        
        Args:
            image: Input image in range [0, 255]
            
        Returns:
            Normalized image in range approximately [-1, 1]
        """
        # Convert to float and normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Apply ImageNet normalization
        image = (image - self.mean) / self.std
        
        return image
    
    def preprocess(self, image: Union[np.ndarray, bytes, str]) -> np.ndarray:
        """
        Complete preprocessing pipeline.
        
        Args:
            image: Input image (array, bytes, or file path)
            
        Returns:
            Preprocessed image ready for model inference
        """
        # Load image if needed
        if isinstance(image, bytes):
            image = self.load_image_from_bytes(image)
        elif isinstance(image, str):
            image = self.load_image_from_path(image)
        
        # Resize
        image = self.resize_image(image)
        
        # Normalize
        image = self.normalize_image(image)
        
        # Add batch dimension
        image = np.expand_dims(image, axis=0)
        
        return image
    
    def preprocess_without_batch(self, image: Union[np.ndarray, bytes, str]) -> np.ndarray:
        """
        Preprocessing without batch dimension (for visualization).
        
        Args:
            image: Input image
            
        Returns:
            Preprocessed image without batch dimension
        """
        if isinstance(image, bytes):
            image = self.load_image_from_bytes(image)
        elif isinstance(image, str):
            image = self.load_image_from_path(image)
        
        image = self.resize_image(image)
        image = self.normalize_image(image)
        
        return image


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
    Useful for enhancing retinal fundus images.
    
    Args:
        image: Input image in BGR format
        clip_limit: Contrast limit for CLAHE
        tile_size: Size of grid (tile_size x tile_size)
        
    Returns:
        Enhanced image
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l = clahe.apply(l)
    
    lab = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    return enhanced


def get_circle_mask(image: np.ndarray) -> np.ndarray:
    """
    Create a circular mask for fundus images to remove borders.
    
    Args:
        image: Input image
        
    Returns:
        Masked image with circular region
    """
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    radius = min(width, height) // 2 - 10
    
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, -1)
    
    if len(image.shape) == 3:
        mask = np.stack([mask] * image.shape[2], axis=2)
    
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image
