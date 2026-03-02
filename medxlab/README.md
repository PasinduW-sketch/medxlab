# MedX Labs - Production-Ready Python Library

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A comprehensive, production-ready Python library for **Signal Processing**, **RF Engineering**, **Electronics**, **IoT Analysis**, and **Professional Visualization**.

## Features

### Signal Processing (`medxlab.signal`)
- FFT and spectral analysis with windowing
- Digital filters (lowpass, highpass, bandpass, notch)
- AI-based signal classification using scikit-learn
- Robust error handling for empty/NaN data

### Matrix & Linear Algebra (`medxlab.matrix`)
- Linear system solvers
- Matrix inversion, eigen decomposition, SVD
- Cholesky and QR decompositions
- Condition number and rank calculations

### IoT Analysis (`medxlab.iot`)
- Sensor data validation and preprocessing
- Anomaly detection algorithms
- Time series resampling and statistics
- Energy consumption analysis
- Predictive maintenance scoring

### Electronics (`medxlab.electronics`)
- Ohm's Law calculations
- Capacitor and inductor reactance
- Impedance calculations (series/parallel)
- RC/RL time constants
- Resonant frequency and quality factor
- Power calculations (DC/AC)

### RF Engineering (`medxlab.rf`)
- **Link Budget**: Free space path loss, fade margin, received power
- **Satellite**: Slant range, Doppler shift, orbital calculations
- **SDR**: FM demodulation, frequency shifting, I/Q correction
- **5G**: Path loss models, capacity calculations, beamforming gain

### Visualization (`medxlab.visualization`)
- Professional signal plotting with downsampling
- Spectrum and spectrogram displays
- Constellation diagrams for I/Q data
- Interactive Plotly support
- Automatic NaN/Inf handling

## Installation

### Basic Installation
```bash
pip install medxlab
```

### With AI Features (scikit-learn)
```bash
pip install medxlab[ai]
```

### With Interactive Plots (Plotly)
```bash
pip install medxlab[interactive]
```

### Full Installation
```bash
pip install medxlab[all]
```

### Development Installation
```bash
git clone https://github.com/medxlab/medxlab.git
cd medxlab
pip install -e ".[dev]"
```

## Quick Start

### Signal Processing
```python
import numpy as np
from medxlab.signal import fft, power_spectrum, bandpass_filter

# Generate a test signal
t = np.linspace(0, 1, 1000)
signal = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 120 * t)

# Compute FFT
spectrum = fft(signal)

# Compute power spectrum
freqs, power = power_spectrum(signal, fs=1000, window='hann')

# Apply bandpass filter
filtered = bandpass_filter(signal, lowcut=40, highcut=60, fs=1000)
```

### RF Link Budget
```python
from medxlab.rf import link_budget, free_space_path_loss

# Calculate path loss
pl = free_space_path_loss(freq_mhz=2400, distance_km=10)

# Complete link budget analysis
budget = link_budget(
    tx_power_dbm=20,
    tx_gain_db=15,
    rx_gain_db=15,
    path_loss_db=pl,
    rx_sensitivity_dbm=-90,
    fade_margin_db=10
)
print(f"Link Status: {budget['status']}")
print(f"Link Margin: {budget['link_margin_db']:.2f} dB")
```

### Electronics Calculations
```python
from medxlab.electronics import (
    ohms_law_voltage, capacitor_reactance, resonant_frequency
)

# Ohm's Law
voltage = ohms_law_voltage(I=0.5, R=100)  # V = I * R

# Capacitive reactance
xc = capacitor_reactance(freq=1000, C=1e-6)

# LC resonant frequency
f_res = resonant_frequency(L=1e-3, C=1e-6)
```

### IoT Sensor Analysis
```python
from medxlab.iot import SensorDataProcessor, anomaly_detection

# Create processor
processor = SensorDataProcessor(sensor_type='temperature', sampling_rate=1.0)

# Validate data
sensor_data = [20.5, 21.0, 20.8, np.nan, 21.2, 100.0, 20.9]
report = processor.validate_data(sensor_data, expected_range=(15, 30))
print(f"Valid: {report['is_valid']}, NaN count: {report['nan_count']}")

# Detect anomalies
anomalies = anomaly_detection(sensor_data, method='zscore', threshold=2.5)
```

### Professional Visualization
```python
from medxlab.visualization import plot_signal, plot_spectrum
import numpy as np

# Generate test signal
t = np.linspace(0, 1, 100000)  # Large dataset
signal = np.sin(2 * np.pi * 1000 * t) + 0.5 * np.random.randn(len(t))

# Plot with automatic downsampling
plot_signal(signal, fs=100000, unit='V', title='Sensor Signal')

# Plot spectrum
freqs = np.fft.fftfreq(len(signal), 1/100000)
power = 20 * np.log10(np.abs(np.fft.fft(signal)) + 1e-12)
plot_spectrum(freqs[:len(freqs)//2], power[:len(power)//2])
```

## Error Handling

MedX Lab provides robust error handling for all operations:

```python
from medxlab.signal import fft
import numpy as np

# Empty input handling
try:
    result = fft([])
except ValueError as e:
    print(f"Error: {e}")  # "Input signal is empty"

# NaN handling (automatically converted to 0)
signal_with_nan = np.array([1, 2, np.nan, 4, 5])
result = fft(signal_with_nan)  # Works without error

# Dimension validation
try:
    result = fft([[1, 2], [3, 4]])  # 2D input
except ValueError as e:
    print(f"Error: {e}")  # "Signal must be 1D"
```

## Project Structure

```
medxlab/
├── medxlab/
│   ├── __init__.py
│   ├── signal/           # Signal processing
│   │   ├── fft.py
│   │   ├── filters.py
│   │   └── ai_classification.py
│   ├── matrix/           # Linear algebra
│   │   └── linear_algebra.py
│   ├── iot/              # IoT analysis
│   │   └── analysis.py
│   ├── electronics/      # Electronics calculations
│   │   └── passive.py
│   ├── rf/               # RF engineering
│   │   ├── linkbudget.py
│   │   ├── satellite.py
│   │   ├── sdr.py
│   │   └── _5g.py
│   └── visualization/    # Plotting
│       └── plot.py
├── tests/                # Test suite
├── docs/                 # Documentation
├── examples/             # Example scripts
├── pyproject.toml
├── README.md
└── LICENSE
```

## Requirements

- Python 3.8+
- NumPy >= 1.21.0
- SciPy >= 1.7.0
- Matplotlib >= 3.4.0

### Optional Dependencies
- scikit-learn >= 1.0.0 (for AI features)
- plotly >= 5.0.0 (for interactive plots)

## Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Testing

Run the test suite with pytest:

```bash
pytest tests/ -v
```

With coverage:

```bash
pytest tests/ --cov=medxlab --cov-report=html
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with [NumPy](https://numpy.org/) and [SciPy](https://scipy.org/)
- Visualization powered by [Matplotlib](https://matplotlib.org/)
- AI features use [scikit-learn](https://scikit-learn.org/)

## Support

- Documentation: https://medxlab.readthedocs.io
- Issues: https://github.com/medxlab/medxlab/issues
- Discussions: https://github.com/medxlab/medxlab/discussions

---

**Made with by the MedX Labs Team**
