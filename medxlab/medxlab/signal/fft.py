"""
FFT and spectral analysis functions with robust error handling.
"""

import numpy as np
import warnings


def fft(signal, n=None):
    """
    Compute the 1-D discrete Fourier Transform.
    
    Parameters:
    -----------
    signal : array_like
        Input signal (1-D array)
    n : int, optional
        Length of the transformed axis. If None, uses input length.
        
    Returns:
    --------
    complex ndarray
        The transformed input array
        
    Raises:
    -------
    ValueError
        If input is empty or not 1-D
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Input signal is empty. Provide a non-empty array.")
    
    # Handle NaN values
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    if signal.ndim != 1:
        raise ValueError(f"Signal must be 1-D, got {signal.ndim}D array with shape {signal.shape}")
    
    return np.fft.fft(signal, n=n)


def ifft(signal, n=None):
    """
    Compute the inverse 1-D discrete Fourier Transform.
    
    Parameters:
    -----------
    signal : array_like
        Input signal (1-D array)
    n : int, optional
        Length of the transformed axis. If None, uses input length.
        
    Returns:
    --------
    complex ndarray
        The inverse transformed input array
        
    Raises:
    -------
    ValueError
        If input is empty or not 1-D
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Input signal is empty. Provide a non-empty array.")
    
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    if signal.ndim != 1:
        raise ValueError(f"Signal must be 1-D, got {signal.ndim}D array with shape {signal.shape}")
    
    return np.fft.ifft(signal, n=n)


def power_spectrum(signal, fs=1.0, window=None):
    """
    Compute the power spectrum of a signal.
    
    Parameters:
    -----------
    signal : array_like
        Input signal (1-D array)
    fs : float, optional
        Sampling frequency in Hz. Default is 1.0
    window : str or tuple, optional
        Window function to apply ('hann', 'hamming', 'blackman'). Default is None.
        
    Returns:
    --------
    freqs : ndarray
        Frequency bins in Hz
    power : ndarray
        Power spectral density values
        
    Raises:
    -------
    ValueError
        If input is empty, not 1-D, or fs is not positive
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Input signal is empty. Provide a non-empty array.")
    
    if fs <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {fs}")
    
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    if signal.ndim != 1:
        raise ValueError(f"Signal must be 1-D, got {signal.ndim}D array with shape {signal.shape}")
    
    # Apply window if specified
    if window is not None:
        if window == 'hann':
            win = np.hanning(len(signal))
        elif window == 'hamming':
            win = np.hamming(len(signal))
        elif window == 'blackman':
            win = np.blackman(len(signal))
        else:
            warnings.warn(f"Unknown window '{window}', using no window", UserWarning)
            win = np.ones(len(signal))
        signal = signal * win
    
    # Compute power spectrum
    fft_result = np.fft.fft(signal)
    power = np.abs(fft_result) ** 2
    freqs = np.fft.fftfreq(len(signal), 1/fs)
    
    return freqs, power


def fft_shift(signal):
    """
    Shift zero-frequency component to center of spectrum.
    
    Parameters:
    -----------
    signal : array_like
        Input signal (1-D array)
        
    Returns:
    --------
    ndarray
        Shifted spectrum
        
    Raises:
    -------
    ValueError
        If input is empty
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Input signal is empty. Provide a non-empty array.")
    
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    return np.fft.fftshift(signal)


def freq_bins(n, fs=1.0):
    """
    Generate frequency bins for FFT output.
    
    Parameters:
    -----------
    n : int
        Number of samples
    fs : float, optional
        Sampling frequency in Hz. Default is 1.0
        
    Returns:
    --------
    ndarray
        Frequency bins in Hz
        
    Raises:
    -------
    ValueError
        If n is not positive or fs is not positive
    """
    if n <= 0:
        raise ValueError(f"Number of samples must be positive, got {n}")
    
    if fs <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {fs}")
    
    return np.fft.fftfreq(n, 1/fs)
