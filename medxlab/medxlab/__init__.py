"""
MedX Labs - A Production-Ready Python Library for Signal Processing, RF, Electronics, IoT, and Visualization.

This library provides robust, error-handled implementations for:
- Signal processing (FFT, filters, AI classification)
- Matrix operations and linear algebra
- IoT data analysis
- Electronics calculations (passive components)
- RF engineering (link budget, satellite, SDR, 5G)
- Professional visualization tools

Author: MedX Labs Team
Version: 1.0.0
License: MIT
"""

__version__ = "1.0.0"
__author__ = "MedX Labs Team"
__license__ = "MIT"

# Import main modules for convenient access
from . import signal
from . import matrix
from . import iot
from . import electronics
from . import rf
from . import visualization

__all__ = [
    "signal",
    "matrix", 
    "iot",
    "electronics",
    "rf",
    "visualization",
]
