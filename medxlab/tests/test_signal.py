"""
Tests for signal processing module.
"""

import numpy as np
import pytest

from medxlab.signal import (
    fft, ifft, power_spectrum, freq_bins,
    lowpass_filter, highpass_filter, bandpass_filter, notch_filter,
    moving_average, savgol_filter
)


class TestFFT:
    """Test FFT functions."""
    
    def test_fft_basic(self):
        """Test basic FFT computation."""
        signal = np.array([1, 0, -1, 0])
        result = fft(signal)
        assert len(result) == len(signal)
        assert np.iscomplexobj(result)
    
    def test_fft_empty_raises(self):
        """Test that empty input raises ValueError."""
        with pytest.raises(ValueError, match="empty"):
            fft([])
    
    def test_fft_wrong_dimensions(self):
        """Test that wrong dimensions raise ValueError."""
        with pytest.raises(ValueError, match="1-D"):
            fft([[1, 2], [3, 4]])
    
    def test_fft_nan_handling(self):
        """Test that NaN values are handled."""
        signal = np.array([1, 2, np.nan, 4])
        result = fft(signal)
        assert len(result) == len(signal)
        assert np.all(np.isfinite(result))
    
    def test_ifft_basic(self):
        """Test basic IFFT computation."""
        signal = np.array([1, 0, -1, 0])
        spectrum = fft(signal)
        reconstructed = ifft(spectrum)
        assert np.allclose(np.real(reconstructed), signal, atol=1e-10)
    
    def test_power_spectrum(self):
        """Test power spectrum computation."""
        signal = np.sin(2 * np.pi * 10 * np.linspace(0, 1, 1000))
        freqs, power = power_spectrum(signal, fs=1000)
        assert len(freqs) == len(power)
        assert len(freqs) == len(signal)
    
    def test_freq_bins(self):
        """Test frequency bins generation."""
        freqs = freq_bins(100, fs=1000)
        assert len(freqs) == 100
        assert freqs[0] == 0
    
    def test_freq_bins_invalid_n(self):
        """Test freq_bins with invalid n."""
        with pytest.raises(ValueError):
            freq_bins(0, fs=1000)
    
    def test_freq_bins_invalid_fs(self):
        """Test freq_bins with invalid fs."""
        with pytest.raises(ValueError):
            freq_bins(100, fs=0)


class TestFilters:
    """Test filter functions."""
    
    def test_lowpass_filter(self):
        """Test lowpass filter."""
        t = np.linspace(0, 1, 1000)
        signal = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 200 * t)
        filtered = lowpass_filter(signal, cutoff=100, fs=1000)
        assert len(filtered) == len(signal)
    
    def test_lowpass_filter_empty(self):
        """Test lowpass filter with empty input."""
        with pytest.raises(ValueError, match="empty"):
            lowpass_filter([], cutoff=100, fs=1000)
    
    def test_lowpass_filter_invalid_cutoff(self):
        """Test lowpass filter with invalid cutoff."""
        with pytest.raises(ValueError):
            lowpass_filter([1, 2, 3], cutoff=-100, fs=1000)
    
    def test_highpass_filter(self):
        """Test highpass filter."""
        t = np.linspace(0, 1, 1000)
        signal = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 200 * t)
        filtered = highpass_filter(signal, cutoff=100, fs=1000)
        assert len(filtered) == len(signal)
    
    def test_bandpass_filter(self):
        """Test bandpass filter."""
        t = np.linspace(0, 1, 1000)
        signal = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 200 * t)
        filtered = bandpass_filter(signal, lowcut=40, highcut=60, fs=1000)
        assert len(filtered) == len(signal)
    
    def test_bandpass_filter_invalid_range(self):
        """Test bandpass filter with invalid range."""
        with pytest.raises(ValueError, match="Lowcut"):
            bandpass_filter([1, 2, 3], lowcut=100, highcut=50, fs=1000)
    
    def test_notch_filter(self):
        """Test notch filter."""
        t = np.linspace(0, 1, 1000)
        signal = np.sin(2 * np.pi * 60 * t)  # 60 Hz interference
        filtered = notch_filter(signal, freq=60, fs=1000)
        assert len(filtered) == len(signal)
    
    def test_moving_average(self):
        """Test moving average filter."""
        signal = np.random.randn(100)
        filtered = moving_average(signal, window_size=10)
        assert len(filtered) == len(signal)
    
    def test_moving_average_invalid_window(self):
        """Test moving average with invalid window."""
        with pytest.raises(ValueError):
            moving_average([1, 2, 3], window_size=0)
    
    def test_savgol_filter(self):
        """Test Savitzky-Golay filter."""
        signal = np.random.randn(100)
        filtered = savgol_filter(signal, window_length=11, polyorder=3)
        assert len(filtered) == len(signal)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
