"""
Software Defined Radio (SDR) tools with robust error handling.
"""

import numpy as np
from scipy import signal as scipy_signal
import warnings


def bandpass_filter(signal, lowcut, highcut, fs, order=4):
    """
    Apply a bandpass filter to an SDR signal.
    
    Parameters:
    -----------
    signal : array_like
        Input signal (complex or real)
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
        
    Raises:
    -------
    ValueError
        If input is invalid
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Signal is empty")
    
    if lowcut <= 0 or highcut <= 0:
        raise ValueError("Cutoff frequencies must be positive")
    
    if lowcut >= highcut:
        raise ValueError(f"Lowcut ({lowcut}) must be less than highcut ({highcut})")
    
    if fs <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {fs}")
    
    if highcut >= fs / 2:
        raise ValueError(f"Highcut ({highcut} Hz) must be less than Nyquist ({fs/2} Hz)")
    
    # Handle NaN/Inf
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    nyquist = fs / 2
    low = lowcut / nyquist
    high = highcut / nyquist
    
    b, a = scipy_signal.butter(order, [low, high], btype='band', analog=False)
    
    # Use filtfilt for zero-phase filtering
    if np.iscomplexobj(signal):
        real_part = scipy_signal.filtfilt(b, a, np.real(signal))
        imag_part = scipy_signal.filtfilt(b, a, np.imag(signal))
        return real_part + 1j * imag_part
    else:
        return scipy_signal.filtfilt(b, a, signal)


def demodulate_fm(signal, fs, deviation_hz=75000, deemphasis=True):
    """
    Demodulate an FM signal.
    
    Parameters:
    -----------
    signal : array_like
        Complex baseband FM signal
    fs : float
        Sampling frequency in Hz
    deviation_hz : float, optional
        Frequency deviation in Hz. Default is 75000 (broadcast FM)
    deemphasis : bool, optional
        Apply deemphasis filter. Default is True
        
    Returns:
    --------
    ndarray
        Demodulated audio signal
        
    Raises:
    -------
    ValueError
        If input is invalid
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Signal is empty")
    
    if fs <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {fs}")
    
    if deviation_hz <= 0:
        raise ValueError(f"Frequency deviation must be positive, got {deviation_hz}")
    
    # Handle NaN/Inf
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Ensure complex signal
    if not np.iscomplexobj(signal):
        warnings.warn("Signal is not complex, converting to analytic signal", UserWarning)
        signal = scipy_signal.hilbert(signal)
    
    # FM demodulation: take derivative of phase
    # Phase is angle of complex signal
    phase = np.angle(signal)
    
    # Unwrap phase to avoid discontinuities
    phase = np.unwrap(phase)
    
    # Instantaneous frequency is derivative of phase
    inst_freq = np.diff(phase) * fs / (2 * np.pi)
    
    # Scale by deviation
    audio = inst_freq / deviation_hz
    
    # Apply deemphasis filter (75 us time constant for broadcast FM)
    if deemphasis:
        tau = 75e-6  # 75 microseconds
        alpha = np.exp(-1 / (fs * tau))
        audio = scipy_signal.lfilter([1 - alpha], [1, -alpha], audio)
    
    return audio


def frequency_shift(signal, shift_hz, fs):
    """
    Shift the frequency of a complex baseband signal.
    
    Parameters:
    -----------
    signal : array_like
        Complex input signal
    shift_hz : float
        Frequency shift in Hz
    fs : float
        Sampling frequency in Hz
        
    Returns:
    --------
    ndarray
        Frequency-shifted signal
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Signal is empty")
    
    if fs <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {fs}")
    
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    n = len(signal)
    t = np.arange(n) / fs
    
    # Complex exponential for frequency shift
    shift_signal = np.exp(2j * np.pi * shift_hz * t)
    
    return signal * shift_signal


def decimate_signal(signal, decimation_factor, filter_order=8):
    """
    Decimate a signal by an integer factor.
    
    Parameters:
    -----------
    signal : array_like
        Input signal
    decimation_factor : int
        Decimation factor (must be >= 1)
    filter_order : int, optional
        Anti-aliasing filter order. Default is 8
        
    Returns:
    --------
    ndarray
        Decimated signal
        
    Raises:
    -------
    ValueError
        If decimation factor is invalid
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Signal is empty")
    
    if not isinstance(decimation_factor, int) or decimation_factor < 1:
        raise ValueError(f"Decimation factor must be a positive integer, got {decimation_factor}")
    
    if decimation_factor == 1:
        return signal
    
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Use scipy's decimate which includes anti-aliasing filter
    return scipy_signal.decimate(signal, decimation_factor, n=filter_order, ftype='iir', zero_phase=True)


def iq_imbalance_correction(iq_signal, gain_imbalance=0, phase_imbalance=0):
    """
    Correct I/Q imbalance in complex baseband signals.
    
    Parameters:
    -----------
    iq_signal : array_like
        Complex I/Q signal
    gain_imbalance : float, optional
        Gain imbalance correction factor. Default is 0
    phase_imbalance : float, optional
        Phase imbalance correction in radians. Default is 0
        
    Returns:
    --------
    ndarray
        Corrected I/Q signal
    """
    iq_signal = np.asarray(iq_signal)
    
    if iq_signal.size == 0:
        raise ValueError("Signal is empty")
    
    if not np.iscomplexobj(iq_signal):
        raise ValueError("Signal must be complex (I/Q)")
    
    iq_signal = np.nan_to_num(iq_signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    I = np.real(iq_signal)
    Q = np.imag(iq_signal)
    
    # Apply correction
    I_corrected = I
    Q_corrected = Q * (1 + gain_imbalance) * np.cos(phase_imbalance) - I * np.sin(phase_imbalance)
    
    return I_corrected + 1j * Q_corrected


def calculate_fft_power(signal, fs, nfft=None):
    """
    Calculate FFT power spectrum of a signal.
    
    Parameters:
    -----------
    signal : array_like
        Input signal
    fs : float
        Sampling frequency in Hz
    nfft : int, optional
        FFT length. If None, uses signal length
        
    Returns:
    --------
    freqs : ndarray
        Frequency bins
    power_db : ndarray
        Power spectrum in dB
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Signal is empty")
    
    if fs <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {fs}")
    
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    if nfft is None:
        nfft = len(signal)
    
    # Compute FFT
    fft_result = np.fft.fft(signal, n=nfft)
    
    # Calculate power spectrum
    power = np.abs(fft_result) ** 2
    
    # Convert to dB
    power_db = 10 * np.log10(power + 1e-12)  # Add small value to avoid log(0)
    
    # Frequency bins
    freqs = np.fft.fftfreq(nfft, 1/fs)
    
    return freqs, power_db


def resample_signal(signal, orig_fs, new_fs, num_samples=None):
    """
    Resample a signal to a new sampling rate.
    
    Parameters:
    -----------
    signal : array_like
        Input signal
    orig_fs : float
        Original sampling frequency in Hz
    new_fs : float
        Target sampling frequency in Hz
    num_samples : int, optional
        Number of samples in output. If None, calculated automatically
        
    Returns:
    --------
    ndarray
        Resampled signal
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Signal is empty")
    
    if orig_fs <= 0:
        raise ValueError(f"Original sampling frequency must be positive, got {orig_fs}")
    
    if new_fs <= 0:
        raise ValueError(f"New sampling frequency must be positive, got {new_fs}")
    
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    if num_samples is None:
        num_samples = int(len(signal) * new_fs / orig_fs)
    
    return scipy_signal.resample(signal, num_samples)
