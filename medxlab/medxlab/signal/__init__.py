"""
Signal Processing Module for MedX Labs.

Provides FFT, filtering, and AI-based signal classification capabilities.
"""

from .fft import fft, ifft, power_spectrum, fft_shift, freq_bins
from .filters import (
    lowpass_filter, highpass_filter, bandpass_filter, 
    notch_filter, moving_average, savgol_filter
)
from .ai_classification import SignalClassifier, SignalPreprocessor

__all__ = [
    # FFT functions
    "fft",
    "ifft", 
    "power_spectrum",
    "fft_shift",
    "freq_bins",
    # Filter functions
    "lowpass_filter",
    "highpass_filter",
    "bandpass_filter",
    "notch_filter",
    "moving_average",
    "savgol_filter",
    # AI classification
    "SignalClassifier",
    "SignalPreprocessor",
]
