"""
Digital filter implementations with robust error handling.
"""

import numpy as np
from scipy import signal as scipy_signal
import warnings


def lowpass_filter(signal, cutoff, fs, order=4):
    """
    Apply a Butterworth lowpass filter.
    
    Parameters:
    -----------
    signal : array_like
        Input signal (1-D array)
    cutoff : float
        Cutoff frequency in Hz
    fs : float
        Sampling frequency in Hz
    order : int, optional
        Filter order. Default is 4
        
    Returns:
    --------
    ndarray
        Filtered signal
        
    Raises:
    -------
    ValueError
        If input is invalid or parameters are out of range
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Input signal is empty")
    
    if signal.ndim != 1:
        raise ValueError(f"Signal must be 1-D, got {signal.ndim}D")
    
    if cutoff <= 0:
        raise ValueError(f"Cutoff frequency must be positive, got {cutoff}")
    
    if fs <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {fs}")
    
    if cutoff >= fs / 2:
        raise ValueError(f"Cutoff ({cutoff} Hz) must be less than Nyquist ({fs/2} Hz)")
    
    if order < 1:
        raise ValueError(f"Filter order must be at least 1, got {order}")
    
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    nyquist = fs / 2
    normal_cutoff = cutoff / nyquist
    
    b, a = scipy_signal.butter(order, normal_cutoff, btype='low', analog=False)
    return scipy_signal.filtfilt(b, a, signal)


def highpass_filter(signal, cutoff, fs, order=4):
    """
    Apply a Butterworth highpass filter.
    
    Parameters:
    -----------
    signal : array_like
        Input signal (1-D array)
    cutoff : float
        Cutoff frequency in Hz
    fs : float
        Sampling frequency in Hz
    order : int, optional
        Filter order. Default is 4
        
    Returns:
    --------
    ndarray
        Filtered signal
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Input signal is empty")
    
    if signal.ndim != 1:
        raise ValueError(f"Signal must be 1-D, got {signal.ndim}D")
    
    if cutoff <= 0:
        raise ValueError(f"Cutoff frequency must be positive, got {cutoff}")
    
    if fs <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {fs}")
    
    if cutoff >= fs / 2:
        raise ValueError(f"Cutoff ({cutoff} Hz) must be less than Nyquist ({fs/2} Hz)")
    
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    nyquist = fs / 2
    normal_cutoff = cutoff / nyquist
    
    b, a = scipy_signal.butter(order, normal_cutoff, btype='high', analog=False)
    return scipy_signal.filtfilt(b, a, signal)


def bandpass_filter(signal, lowcut, highcut, fs, order=4):
    """
    Apply a Butterworth bandpass filter.
    
    Parameters:
    -----------
    signal : array_like
        Input signal (1-D array)
    lowcut : float
        Lower cutoff frequency in Hz
    highcut : float
        Upper cutoff frequency in Hz
    fs : float
        Sampling frequency in Hz
    order : int, optional
        Filter order. Default is 4
        
    Returns:
    --------
    ndarray
        Filtered signal
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Input signal is empty")
    
    if signal.ndim != 1:
        raise ValueError(f"Signal must be 1-D, got {signal.ndim}D")
    
    if lowcut <= 0 or highcut <= 0:
        raise ValueError("Cutoff frequencies must be positive")
    
    if lowcut >= highcut:
        raise ValueError(f"Lowcut ({lowcut}) must be less than highcut ({highcut})")
    
    if fs <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {fs}")
    
    if highcut >= fs / 2:
        raise ValueError(f"Highcut ({highcut} Hz) must be less than Nyquist ({fs/2} Hz)")
    
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    nyquist = fs / 2
    low = lowcut / nyquist
    high = highcut / nyquist
    
    b, a = scipy_signal.butter(order, [low, high], btype='band', analog=False)
    return scipy_signal.filtfilt(b, a, signal)


def notch_filter(signal, freq, fs, quality=30):
    """
    Apply a notch filter to remove a specific frequency.
    
    Parameters:
    -----------
    signal : array_like
        Input signal (1-D array)
    freq : float
        Frequency to remove in Hz
    fs : float
        Sampling frequency in Hz
    quality : float, optional
        Quality factor. Default is 30
        
    Returns:
    --------
    ndarray
        Filtered signal
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Input signal is empty")
    
    if signal.ndim != 1:
        raise ValueError(f"Signal must be 1-D, got {signal.ndim}D")
    
    if freq <= 0:
        raise ValueError(f"Notch frequency must be positive, got {freq}")
    
    if fs <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {fs}")
    
    if freq >= fs / 2:
        raise ValueError(f"Notch frequency ({freq} Hz) must be less than Nyquist ({fs/2} Hz)")
    
    if quality <= 0:
        raise ValueError(f"Quality factor must be positive, got {quality}")
    
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    b, a = scipy_signal.iirnotch(freq, quality, fs)
    return scipy_signal.filtfilt(b, a, signal)


def moving_average(signal, window_size):
    """
    Apply a moving average filter.
    
    Parameters:
    -----------
    signal : array_like
        Input signal (1-D array)
    window_size : int
        Size of the moving window
        
    Returns:
    --------
    ndarray
        Smoothed signal
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Input signal is empty")
    
    if signal.ndim != 1:
        raise ValueError(f"Signal must be 1-D, got {signal.ndim}D")
    
    if window_size < 1:
        raise ValueError(f"Window size must be at least 1, got {window_size}")
    
    if window_size > len(signal):
        raise ValueError(f"Window size ({window_size}) cannot exceed signal length ({len(signal)})")
    
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    kernel = np.ones(window_size) / window_size
    return np.convolve(signal, kernel, mode='same')


def savgol_filter(signal, window_length=51, polyorder=3):
    """
    Apply a Savitzky-Golay filter for smoothing.
    
    Parameters:
    -----------
    signal : array_like
        Input signal (1-D array)
    window_length : int, optional
        Length of the filter window. Must be odd. Default is 51
    polyorder : int, optional
        Order of the polynomial. Default is 3
        
    Returns:
    --------
    ndarray
        Smoothed signal
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Input signal is empty")
    
    if signal.ndim != 1:
        raise ValueError(f"Signal must be 1-D, got {signal.ndim}D")
    
    if window_length < 1:
        raise ValueError(f"Window length must be positive, got {window_length}")
    
    if window_length % 2 == 0:
        window_length += 1
        warnings.warn(f"Window length must be odd, using {window_length}", UserWarning)
    
    if polyorder < 0:
        raise ValueError(f"Polynomial order must be non-negative, got {polyorder}")
    
    if polyorder >= window_length:
        raise ValueError(f"Polyorder ({polyorder}) must be less than window_length ({window_length})")
    
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    return scipy_signal.savgol_filter(signal, window_length, polyorder)
