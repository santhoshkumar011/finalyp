"""
Convolutional Block Attention Module (CBAM) implementation.
Reference: https://arxiv.org/abs/1807.06521
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class ChannelAttention(layers.Layer):
    """Channel Attention module."""
    
    def __init__(self, channels: int, reduction_ratio: int = 16, **kwargs):
        """
        Initialize Channel Attention.
        
        Args:
            channels: Number of input channels
            reduction_ratio: Reduction ratio for bottleneck
        """
        super(ChannelAttention, self).__init__(**kwargs)
        self.channels = channels
        self.reduction_ratio = reduction_ratio
        
        # Adaptive average pooling
        self.avg_pool = layers.GlobalAveragePooling2D(keepdims=True)
        self.max_pool = layers.GlobalMaxPooling2D(keepdims=True)
        
        # MLP
        self.fc1 = layers.Dense(channels // reduction_ratio, activation='relu')
        self.fc2 = layers.Dense(channels)
        
        self.reshape = layers.Reshape((1, 1, channels))
    
    def call(self, inputs):
        """
        Apply channel attention.
        
        Args:
            inputs: Input tensor [B, H, W, C]
            
        Returns:
            Attention-weighted output
        """
        # Average pooling path
        avg = self.avg_pool(inputs)  # [B, 1, 1, C] or [B, C] depending on backend
        if len(avg.shape) == 2:  # Handle case where GlobalAveragePooling2D returns [B, C]
            avg = tf.expand_dims(avg, axis=1)
            avg = tf.expand_dims(avg, axis=1)
        
        avg = self.fc1(avg)
        avg = self.fc2(avg)
        
        # Max pooling path
        max_pool = self.max_pool(inputs)
        if len(max_pool.shape) == 2:
            max_pool = tf.expand_dims(max_pool, axis=1)
            max_pool = tf.expand_dims(max_pool, axis=1)
        
        max_pool = self.fc1(max_pool)
        max_pool = self.fc2(max_pool)
        
        # Add and apply sigmoid
        channel_attention = avg + max_pool
        channel_attention = tf.nn.sigmoid(channel_attention)
        
        # Reshape if needed
        if len(channel_attention.shape) == 2:
            channel_attention = tf.expand_dims(channel_attention, axis=1)
            channel_attention = tf.expand_dims(channel_attention, axis=1)
        
        return inputs * channel_attention


class SpatialAttention(layers.Layer):
    """Spatial Attention module."""
    
    def __init__(self, kernel_size: int = 7, **kwargs):
        """
        Initialize Spatial Attention.
        
        Args:
            kernel_size: Kernel size for convolution
        """
        super(SpatialAttention, self).__init__(**kwargs)
        self.kernel_size = kernel_size
        
        padding = (kernel_size - 1) // 2
        self.conv = layers.Conv2D(
            1,
            kernel_size=kernel_size,
            strides=1,
            padding='same',
            activation='sigmoid'
        )
    
    def call(self, inputs):
        """
        Apply spatial attention.
        
        Args:
            inputs: Input tensor [B, H, W, C]
            
        Returns:
            Attention-weighted output
        """
        # Channel-wise statistics
        avg_pool = tf.reduce_mean(inputs, axis=3, keepdims=True)
        max_pool = tf.reduce_max(inputs, axis=3, keepdims=True)
        
        # Concatenate
        concat = tf.concat([avg_pool, max_pool], axis=3)
        
        # Apply convolution
        spatial_attention = self.conv(concat)
        
        return inputs * spatial_attention


class CBAM(layers.Layer):
    """Convolutional Block Attention Module (CBAM)."""
    
    def __init__(self, channels: int, reduction_ratio: int = 16, kernel_size: int = 7, **kwargs):
        """
        Initialize CBAM.
        
        Args:
            channels: Number of input channels
            reduction_ratio: Reduction ratio for channel attention
            kernel_size: Kernel size for spatial attention
        """
        super(CBAM, self).__init__(**kwargs)
        self.channel_attention = ChannelAttention(channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def call(self, inputs):
        """
        Apply CBAM attention.
        
        Args:
            inputs: Input tensor [B, H, W, C]
            
        Returns:
            Attention-weighted output
        """
        # Apply channel attention
        x = self.channel_attention(inputs)
        
        # Apply spatial attention
        x = self.spatial_attention(x)
        
        return x


def create_cbam_block(x, filters: int, reduction_ratio: int = 16):
    """
    Convenience function to add CBAM to a model.
    
    Args:
        x: Input tensor
        filters: Number of filters
        reduction_ratio: Reduction ratio for channel attention
        
    Returns:
        Output tensor with CBAM applied
    """
    cbam = CBAM(filters, reduction_ratio)
    return cbam(x)
