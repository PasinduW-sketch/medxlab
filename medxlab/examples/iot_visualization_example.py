"""
MedX Labs - IoT and Visualization Examples
==========================================

This example demonstrates IoT sensor data analysis and professional
visualization capabilities.
"""

import numpy as np
import matplotlib.pyplot as plt

from medxlab.iot import (
    SensorDataProcessor, anomaly_detection, moving_statistics,
    resample_timeseries, detect_outliers, correlation_analysis,
    energy_consumption_analysis, predictive_maintenance_score
)

from medxlab.visualization import (
    plot_signal, plot_spectrum, plot_time_frequency,
    plot_correlation, set_plot_style
)


def example_iot_sensor_processing():
    """Example: IoT Sensor Data Processing"""
    print("=" * 60)
    print("Example 1: IoT Sensor Data Processing")
    print("=" * 60)
    
    # Create sensor processor
    processor = SensorDataProcessor(
        sensor_type='temperature',
        sampling_rate=1.0  # 1 Hz
    )
    
    # Generate synthetic temperature data with issues
    np.random.seed(42)
    t = np.linspace(0, 3600, 3600)  # 1 hour of data
    
    # Normal temperature variation (20-25°C)
    temp_base = 22.5 + 2 * np.sin(2 * np.pi * t / 3600)
    noise = 0.3 * np.random.randn(len(t))
    
    # Add some anomalies
    temp_data = temp_base + noise
    temp_data[1000:1020] = np.nan  # Missing data
    temp_data[2000] = 85  # Sensor malfunction (spike)
    temp_data[2500:2550] += 5  # Gradual overheating
    
    print(f"\nGenerated {len(temp_data)} temperature readings")
    
    # Validate data
    print("\nData Validation:")
    report = processor.validate_data(temp_data, expected_range=(15, 30))
    print(f"  Total samples: {report['total_samples']}")
    print(f"  Valid samples: {report['valid_samples']}")
    print(f"  NaN count: {report['nan_count']}")
    print(f"  Out of range: {report.get('out_of_range', 0)}")
    print(f"  Is valid: {report['is_valid']}")
    
    # Preprocess data
    print("\nPreprocessing...")
    clean_data = processor.preprocess(temp_data, remove_outliers=True)
    print(f"  Clean data length: {len(clean_data)}")
    
    # Detect anomalies
    print("\nAnomaly Detection:")
    anomalies = anomaly_detection(clean_data, method='zscore', threshold=2.5)
    anomaly_count = np.sum(anomalies)
    print(f"  Anomalies detected: {anomaly_count} ({100*anomaly_count/len(clean_data):.2f}%)")
    
    # Moving statistics
    print("\nMoving Statistics (window=60s):")
    stats = moving_statistics(clean_data, window_size=60)
    print(f"  Mean range: [{stats['mean'].min():.2f}, {stats['mean'].max():.2f}]")
    print(f"  Std range: [{stats['std'].min():.2f}, {stats['std'].max():.2f}]")
    
    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    
    # Raw data
    axes[0].plot(t/60, temp_data, 'b-', alpha=0.5, label='Raw')
    axes[0].axhline(y=30, color='r', linestyle='--', alpha=0.5, label='Upper limit')
    axes[0].axhline(y=15, color='r', linestyle='--', alpha=0.5, label='Lower limit')
    axes[0].set_ylabel('Temperature (°C)')
    axes[0].set_title('IoT Sensor Data Analysis')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Clean data with anomalies marked
    axes[1].plot(t[:len(clean_data)]/60, clean_data, 'g-', label='Clean')
    anomaly_times = t[:len(clean_data)][anomalies]
    anomaly_values = clean_data[anomalies]
    axes[1].scatter(anomaly_times/60, anomaly_values, c='red', s=10, label='Anomalies')
    axes[1].set_ylabel('Temperature (°C)')
    axes[1].set_title('Cleaned Data with Anomalies')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Moving statistics
    time_stats = t[:len(stats['mean'])]/60
    axes[2].plot(time_stats, stats['mean'], 'b-', label='Mean')
    axes[2].fill_between(time_stats, 
                         stats['mean'] - stats['std'],
                         stats['mean'] + stats['std'],
                         alpha=0.3, label='±1 Std Dev')
    axes[2].set_xlabel('Time (minutes)')
    axes[2].set_ylabel('Temperature (°C)')
    axes[2].set_title('Moving Statistics')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('iot_sensor_analysis.png', dpi=150)
    print("\nPlot saved as 'iot_sensor_analysis.png'")
    plt.close()


def example_energy_analysis():
    """Example: Energy Consumption Analysis"""
    print("\n" + "=" * 60)
    print("Example 2: Energy Consumption Analysis")
    print("=" * 60)
    
    # Generate power consumption data for a smart building
    np.random.seed(42)
    hours = 24
    samples_per_hour = 4  # Every 15 minutes
    total_samples = hours * samples_per_hour
    
    t = np.linspace(0, hours, total_samples)
    
    # Base load (always on)
    base_load = 500  # Watts
    
    # Daily pattern (higher during day)
    daily_pattern = 1000 * (np.sin(2 * np.pi * (t - 6) / 24) + 1) / 2
    daily_pattern = np.maximum(daily_pattern, 0)  # No negative power
    
    # Random variations
    noise = 100 * np.random.randn(total_samples)
    
    power_data = base_load + daily_pattern + noise
    power_data = np.maximum(power_data, 0)  # No negative power
    
    print(f"\nGenerated {total_samples} power readings over {hours} hours")
    
    # Analyze energy consumption
    time_interval = 1 / samples_per_hour  # hours
    cost_per_kwh = 0.12  # $0.12 per kWh
    
    analysis = energy_consumption_analysis(
        power_data, 
        time_interval=time_interval,
        cost_per_kwh=cost_per_kwh
    )
    
    print(f"\nEnergy Consumption Analysis:")
    print(f"  Total Energy: {analysis['total_energy_kwh']:.2f} kWh")
    print(f"  Average Power: {analysis['average_power_w']:.0f} W")
    print(f"  Peak Power: {analysis['peak_power_w']:.0f} W")
    print(f"  Min Power: {analysis['min_power_w']:.0f} W")
    print(f"  Total Cost: ${analysis['total_cost']:.2f}")
    print(f"  Duration: {analysis['duration_hours']:.1f} hours")
    
    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    axes[0].plot(t, power_data, 'b-', linewidth=1)
    axes[0].axhline(y=analysis['average_power_w'], color='r', 
                    linestyle='--', label=f"Average: {analysis['average_power_w']:.0f}W")
    axes[0].fill_between(t, power_data, alpha=0.3)
    axes[0].set_xlabel('Hour of Day')
    axes[0].set_ylabel('Power (W)')
    axes[0].set_title('24-Hour Power Consumption')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0, 24])
    
    # Cumulative energy
    cumulative_kwh = np.cumsum(power_data / 1000 * time_interval)
    axes[1].plot(t, cumulative_kwh, 'g-', linewidth=2)
    axes[1].fill_between(t, cumulative_kwh, alpha=0.3, color='green')
    axes[1].set_xlabel('Hour of Day')
    axes[1].set_ylabel('Cumulative Energy (kWh)')
    axes[1].set_title(f'Cumulative Energy Consumption (Total: {cumulative_kwh[-1]:.2f} kWh)')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim([0, 24])
    
    plt.tight_layout()
    plt.savefig('energy_consumption.png', dpi=150)
    print("\nPlot saved as 'energy_consumption.png'")
    plt.close()


def example_predictive_maintenance():
    """Example: Predictive Maintenance"""
    print("\n" + "=" * 60)
    print("Example 3: Predictive Maintenance")
    print("=" * 60)
    
    # Simulate sensor data from industrial equipment
    np.random.seed(42)
    n_samples = 100
    
    # Temperature sensor (normal: 60-70°C, warning: 70-80°C, critical: >80°C)
    temp_data = np.linspace(65, 82, n_samples) + 2 * np.random.randn(n_samples)
    
    # Vibration sensor (normal: <5 mm/s, warning: 5-10 mm/s, critical: >10 mm/s)
    vibration_data = np.linspace(3, 12, n_samples) + 0.5 * np.random.randn(n_samples)
    
    # Pressure sensor (normal: 100-120 psi, warning: 120-140 psi, critical: >140 psi)
    pressure_data = np.linspace(110, 145, n_samples) + 3 * np.random.randn(n_samples)
    
    sensor_data = {
        'temperature': temp_data,
        'vibration': vibration_data,
        'pressure': pressure_data
    }
    
    # Define thresholds
    thresholds = {
        'temperature': (70, 80),    # (warning, critical)
        'vibration': (5, 10),
        'pressure': (120, 140)
    }
    
    print(f"\nSensor Data Summary:")
    for sensor, data in sensor_data.items():
        print(f"  {sensor.capitalize()}: current={data[-1]:.1f}, "
              f"min={data.min():.1f}, max={data.max():.1f}")
    
    # Calculate maintenance score
    maintenance = predictive_maintenance_score(sensor_data, thresholds)
    
    print(f"\nPredictive Maintenance Analysis:")
    print(f"  Overall Score: {maintenance['overall_score']:.1f}/100")
    print(f"  Alerts ({len(maintenance['alerts'])}):")
    for alert in maintenance['alerts']:
        print(f"    - {alert}")
    print(f"  Recommendation: {maintenance['recommendation']}")
    
    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    
    sensors = ['temperature', 'vibration', 'pressure']
    colors = ['red', 'blue', 'green']
    units = ['°C', 'mm/s', 'psi']
    
    for i, (sensor, color, unit) in enumerate(zip(sensors, colors, units)):
        data = sensor_data[sensor]
        warn_thresh, crit_thresh = thresholds[sensor]
        
        axes[i].plot(data, color=color, linewidth=1.5, label=sensor.capitalize())
        axes[i].axhline(y=warn_thresh, color='orange', linestyle='--', 
                        alpha=0.7, label='Warning')
        axes[i].axhline(y=crit_thresh, color='red', linestyle='--', 
                        alpha=0.7, label='Critical')
        axes[i].fill_between(range(len(data)), crit_thresh, max(data.max(), crit_thresh*1.1), 
                            alpha=0.2, color='red')
        axes[i].set_ylabel(f'{sensor.capitalize()} ({unit})')
        axes[i].legend(loc='upper left')
        axes[i].grid(True, alpha=0.3)
        
        # Add score annotation
        score = maintenance['sensor_scores'][sensor]['score']
        axes[i].text(0.02, 0.95, f'Score: {score:.0f}', 
                    transform=axes[i].transAxes, fontsize=10,
                    verticalalignment='top', bbox=dict(boxstyle='round', 
                    facecolor='white', alpha=0.8))
    
    axes[-1].set_xlabel('Time (samples)')
    axes[0].set_title(f'Predictive Maintenance Monitoring (Overall Score: {maintenance["overall_score"]:.0f})')
    
    plt.tight_layout()
    plt.savefig('predictive_maintenance.png', dpi=150)
    print("\nPlot saved as 'predictive_maintenance.png'")
    plt.close()


def example_visualization():
    """Example: Professional Visualization"""
    print("\n" + "=" * 60)
    print("Example 4: Professional Visualization")
    print("=" * 60)
    
    # Set professional style
    set_plot_style('seaborn-v0_8-whitegrid')
    
    # Generate test signals
    fs = 10000
    t = np.linspace(0, 1, fs)
    
    # Multi-channel signal
    signal_ch1 = np.sin(2 * np.pi * 50 * t) + 0.5 * np.random.randn(len(t))
    signal_ch2 = np.sin(2 * np.pi * 120 * t) + 0.3 * np.random.randn(len(t))
    multi_channel = np.vstack([signal_ch1, signal_ch2])
    
    print(f"\nGenerated multi-channel signal: {multi_channel.shape}")
    
    # Use MedX Lab visualization functions
    print("\nCreating visualizations...")
    
    # Plot signal (will auto-downsample)
    plot_signal(multi_channel, time=t, unit='V', title='Multi-Channel Signal',
                figsize=(10, 6), save_path='viz_signal.png')
    print("  - viz_signal.png")
    
    # Plot spectrum
    freqs = np.fft.fftfreq(len(t), 1/fs)
    fft_vals = np.fft.fft(signal_ch1)
    power_db = 20 * np.log10(np.abs(fft_vals) + 1e-12)
    
    plot_spectrum(freqs[:len(freqs)//2], power_db[:len(power_db)//2],
                  title='Power Spectrum', save_path='viz_spectrum.png')
    print("  - viz_spectrum.png")
    
    # Plot time-frequency (spectrogram)
    plot_time_frequency(signal_ch1, fs=fs, nfft=256, overlap=128,
                        title='Spectrogram', save_path='viz_spectrogram.png')
    print("  - viz_spectrogram.png")
    
    # Plot correlation
    plot_correlation(signal_ch1, signal_ch2, title='Channel Correlation',
                     save_path='viz_correlation.png')
    print("  - viz_correlation.png")
    
    print("\nAll visualizations saved!")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("MedX Labs - IoT and Visualization Examples")
    print("=" * 60)
    
    example_iot_sensor_processing()
    example_energy_analysis()
    example_predictive_maintenance()
    example_visualization()
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
