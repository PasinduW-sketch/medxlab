"""
MedX Labs - Signal Processing Examples
======================================

This example demonstrates the signal processing capabilities of MedX Labs,
including FFT, filtering, and AI-based classification.
"""

import numpy as np
import matplotlib.pyplot as plt

# Import MedX Lab modules
from medxlab.signal import (
    fft, ifft, power_spectrum, freq_bins,
    lowpass_filter, highpass_filter, bandpass_filter, notch_filter,
    SignalClassifier, SignalPreprocessor
)


def example_fft_analysis():
    """Example: FFT and spectral analysis"""
    print("=" * 60)
    print("Example 1: FFT and Spectral Analysis")
    print("=" * 60)
    
    # Generate a test signal with multiple frequency components
    fs = 1000  # Sampling frequency
    t = np.linspace(0, 1, fs, endpoint=False)
    
    # Create signal: 50 Hz + 120 Hz + noise
    signal = (np.sin(2 * np.pi * 50 * t) + 
              0.5 * np.sin(2 * np.pi * 120 * t) + 
              0.3 * np.random.randn(len(t)))
    
    print(f"Signal length: {len(signal)} samples")
    print(f"Sampling frequency: {fs} Hz")
    
    # Compute FFT
    spectrum = fft(signal)
    freqs = freq_bins(len(signal), fs)
    
    # Compute power spectrum
    freqs_psd, power = power_spectrum(signal, fs=fs, window='hann')
    
    # Find dominant frequencies
    positive_freqs = freqs_psd[:len(freqs_psd)//2]
    positive_power = power[:len(power)//2]
    peak_indices = np.argsort(positive_power)[-3:][::-1]
    
    print(f"\nDominant frequencies:")
    for idx in peak_indices:
        print(f"  {positive_freqs[idx]:.1f} Hz: {positive_power[idx]:.2f}")
    
    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    
    axes[0].plot(t[:200], signal[:200])
    axes[0].set_title('Time Domain Signal (first 200 ms)')
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Amplitude')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(positive_freqs, 10*np.log10(positive_power + 1e-12))
    axes[1].set_title('Power Spectrum')
    axes[1].set_xlabel('Frequency (Hz)')
    axes[1].set_ylabel('Power (dB)')
    axes[1].set_xlim([0, 200])
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('fft_analysis.png', dpi=150)
    print("\nPlot saved as 'fft_analysis.png'")
    plt.close()


def example_filtering():
    """Example: Digital filtering"""
    print("\n" + "=" * 60)
    print("Example 2: Digital Filtering")
    print("=" * 60)
    
    # Generate noisy signal
    fs = 1000
    t = np.linspace(0, 1, fs, endpoint=False)
    
    # Signal with 60 Hz interference
    clean_signal = np.sin(2 * np.pi * 50 * t)
    interference = 0.8 * np.sin(2 * np.pi * 60 * t)
    noise = 0.2 * np.random.randn(len(t))
    noisy_signal = clean_signal + interference + noise
    
    print(f"Original signal: 50 Hz sine wave")
    print(f"Interference: 60 Hz (power line)")
    print(f"Added noise: Gaussian")
    
    # Apply notch filter to remove 60 Hz
    filtered_notch = notch_filter(noisy_signal, freq=60, fs=fs, quality=30)
    
    # Apply lowpass filter
    filtered_lowpass = lowpass_filter(noisy_signal, cutoff=100, fs=fs, order=4)
    
    # Apply bandpass filter
    filtered_bandpass = bandpass_filter(noisy_signal, lowcut=40, highcut=60, fs=fs)
    
    # Calculate SNR improvement
    def calculate_snr(signal, original):
        noise = signal - original
        return 10 * np.log10(np.mean(original**2) / np.mean(noise**2))
    
    snr_before = calculate_snr(noisy_signal, clean_signal)
    snr_after = calculate_snr(filtered_notch, clean_signal)
    
    print(f"\nSNR before filtering: {snr_before:.2f} dB")
    print(f"SNR after notch filter: {snr_after:.2f} dB")
    print(f"SNR improvement: {snr_after - snr_before:.2f} dB")
    
    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    axes[0, 0].plot(t[:200], noisy_signal[:200])
    axes[0, 0].set_title('Noisy Signal (with 60 Hz interference)')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(t[:200], filtered_notch[:200])
    axes[0, 1].set_title('After Notch Filter (60 Hz removed)')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(t[:200], filtered_lowpass[:200])
    axes[1, 0].set_title('After Lowpass Filter')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(t[:200], filtered_bandpass[:200])
    axes[1, 1].set_title('After Bandpass Filter (40-60 Hz)')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('filtering.png', dpi=150)
    print("\nPlot saved as 'filtering.png'")
    plt.close()


def example_ai_classification():
    """Example: AI-based signal classification"""
    print("\n" + "=" * 60)
    print("Example 3: AI Signal Classification")
    print("=" * 60)
    
    try:
        # Generate training data
        np.random.seed(42)
        n_samples = 500
        
        # Class 0: Low frequency sine waves
        class_0 = []
        for _ in range(n_samples // 2):
            t = np.linspace(0, 1, 100)
            freq = np.random.uniform(5, 15)
            signal = np.sin(2 * np.pi * freq * t) + 0.1 * np.random.randn(100)
            class_0.append(signal)
        
        # Class 1: High frequency sine waves
        class_1 = []
        for _ in range(n_samples // 2):
            t = np.linspace(0, 1, 100)
            freq = np.random.uniform(30, 50)
            signal = np.sin(2 * np.pi * freq * t) + 0.1 * np.random.randn(100)
            class_1.append(signal)
        
        # Combine data
        X = np.vstack([class_0, class_1])
        y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))
        
        # Shuffle
        indices = np.random.permutation(n_samples)
        X = X[indices]
        y = y[indices]
        
        # Split into train and test
        split = int(0.8 * n_samples)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        
        print(f"Training samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        
        # Extract features using preprocessor
        preprocessor = SignalPreprocessor(normalize=True)
        X_train_features = preprocessor.extract_features(X_train)
        X_test_features = preprocessor.extract_features(X_test)
        
        print(f"Features per sample: {X_train_features.shape[1]}")
        
        # Train classifier
        classifier = SignalClassifier(model_type='random_forest', n_estimators=50)
        classifier.train(X_train_features, y_train)
        
        # Evaluate
        results = classifier.evaluate(X_test_features, y_test)
        
        print(f"\nClassification Results:")
        print(f"  Accuracy: {results['accuracy']*100:.2f}%")
        print(f"  Class 0 precision: {results['classification_report']['0']['precision']:.3f}")
        print(f"  Class 1 precision: {results['classification_report']['1']['precision']:.3f}")
        
        # Test on new signal
        t = np.linspace(0, 1, 100)
        test_signal_low = np.sin(2 * np.pi * 10 * t) + 0.1 * np.random.randn(100)
        test_signal_high = np.sin(2 * np.pi * 40 * t) + 0.1 * np.random.randn(100)
        
        test_features = preprocessor.extract_features([test_signal_low, test_signal_high])
        predictions = classifier.predict(test_features)
        
        print(f"\nPredictions on new signals:")
        print(f"  Low frequency (10 Hz): Class {predictions[0]} (expected: 0)")
        print(f"  High frequency (40 Hz): Class {predictions[1]} (expected: 1)")
        
    except ImportError as e:
        print(f"Skipping AI example: {e}")
        print("Install scikit-learn to use AI features: pip install scikit-learn")


def example_error_handling():
    """Example: Error handling"""
    print("\n" + "=" * 60)
    print("Example 4: Robust Error Handling")
    print("=" * 60)
    
    # Empty input
    print("\n1. Empty input handling:")
    try:
        fft([])
    except ValueError as e:
        print(f"   Caught error: {e}")
    
    # Wrong dimensions
    print("\n2. Dimension validation:")
    try:
        fft([[1, 2], [3, 4]])
    except ValueError as e:
        print(f"   Caught error: {e}")
    
    # NaN handling (automatic conversion)
    print("\n3. NaN handling (automatic conversion to 0):")
    signal_with_nan = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
    result = fft(signal_with_nan)
    print(f"   Input with NaN: {signal_with_nan}")
    print(f"   FFT computed successfully (length: {len(result)})")
    
    # Invalid filter parameters
    print("\n4. Invalid parameter handling:")
    try:
        signal = np.random.randn(100)
        bandpass_filter(signal, lowcut=100, highcut=50, fs=1000)
    except ValueError as e:
        print(f"   Caught error: {e}")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("MedX Labs - Signal Processing Examples")
    print("=" * 60)
    
    example_fft_analysis()
    example_filtering()
    example_ai_classification()
    example_error_handling()
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
