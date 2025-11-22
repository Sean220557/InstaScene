
import warnings
import torch
import numpy as np

class CUDACompatibleKNN:
    """CUDA-compatible wrapper for simple_knn functionality"""
    
    def __init__(self):
        self.use_cuda = torch.cuda.is_available()
        
    def distCUDA2(self, points):
        """Fallback implementation using PyTorch"""
        if not isinstance(points, torch.Tensor):
            points = torch.tensor(points, dtype=torch.float32)
            
        if self.use_cuda and points.device.type == 'cpu':
            points = points.cuda()
            
        # Simple pairwise distance computation
        # This is a fallback - in production you'd want more optimized KNN
        distances = torch.cdist(points, points)
        return distances

# Create fallback module
try:
    from simple_knn._C import distCUDA2
    print("✓ Original simple_knn CUDA module loaded successfully")
except ImportError as e:
    print(f"⚠ Original simple_knn failed ({e}), using fallback")
    _knn_fallback = CUDACompatibleKNN()
    distCUDA2 = _knn_fallback.distCUDA2
