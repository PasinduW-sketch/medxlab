"""
IoT sensor data analysis with robust error handling.
"""

import numpy as np
from scipy import stats
import warnings


class SensorDataProcessor:
    """
    Processor for IoT sensor data with validation and preprocessing.
    """
    
    def __init__(self, sensor_type='generic', sampling_rate=1.0):
        """
        Initialize the sensor data processor.
        
        Parameters:
        -----------
        sensor_type : str, optional
            Type of sensor ('temperature', 'pressure', 'humidity', etc.)
        sampling_rate : float, optional
            Sampling rate in Hz
        """
        self.sensor_type = sensor_type
        self.sampling_rate = sampling_rate
        self.data_history = []
        
    def validate_data(self, data, expected_range=None):
        """
        Validate sensor data for quality issues.
        
        Parameters:
        -----------
        data : array_like
            Sensor readings
        expected_range : tuple, optional
            Expected (min, max) range for valid data
            
        Returns:
        --------
        dict
            Validation report with statistics
        """
        data = np.asarray(data)
        
        if data.size == 0:
            raise ValueError("Data is empty")
        
        report = {
            'total_samples': len(data),
            'nan_count': np.sum(np.isnan(data)),
            'inf_count': np.sum(np.isinf(data)),
            'valid_samples': np.sum(np.isfinite(data)),
            'min': np.nanmin(data),
            'max': np.nanmax(data),
            'mean': np.nanmean(data),
            'std': np.nanstd(data),
            'out_of_range': 0,
            'is_valid': True
        }
        
        # Check expected range
        if expected_range is not None:
            min_val, max_val = expected_range
            out_of_range = np.sum((data < min_val) | (data > max_val))
            report['out_of_range'] = out_of_range
            report['range_violations_pct'] = 100 * out_of_range / len(data)
            
        # Determine if data is valid
        if report['nan_count'] > 0.1 * len(data):
            report['is_valid'] = False
            report['error'] = 'Too many NaN values (>10%)'
        elif report['inf_count'] > 0:
            report['is_valid'] = False
            report['error'] = 'Infinite values detected'
            
        return report
    
    def preprocess(self, data, remove_outliers=True, outlier_threshold=3):
        """
        Preprocess sensor data by cleaning and normalizing.
        
        Parameters:
        -----------
        data : array_like
            Raw sensor data
        remove_outliers : bool, optional
            Whether to remove outliers
        outlier_threshold : float, optional
            Z-score threshold for outlier detection
            
        Returns:
        --------
        ndarray
            Cleaned data
        """
        data = np.asarray(data, dtype=float)
        
        if data.size == 0:
            raise ValueError("Data is empty")
        
        # Replace NaN with interpolated values
        mask = np.isnan(data)
        if np.any(mask):
            data[mask] = np.interp(np.where(mask)[0], 
                                   np.where(~mask)[0], 
                                   data[~mask])
        
        # Replace inf with max finite value
        finite_max = np.max(data[np.isfinite(data)]) if np.any(np.isfinite(data)) else 0
        finite_min = np.min(data[np.isfinite(data)]) if np.any(np.isfinite(data)) else 0
        data[np.isposinf(data)] = finite_max
        data[np.isneginf(data)] = finite_min
        
        # Remove outliers
        if remove_outliers:
            z_scores = np.abs(stats.zscore(data))
            outlier_mask = z_scores < outlier_threshold
            if np.any(outlier_mask):
                data = data[outlier_mask]
            else:
                warnings.warn("All data points detected as outliers, keeping original data", UserWarning)
        
        return data


def anomaly_detection(data, method='zscore', threshold=3.0):
    """
    Detect anomalies in sensor data.
    
    Parameters:
    -----------
    data : array_like
        Input data
    method : str, optional
        Detection method ('zscore', 'iqr', 'isolation_forest')
    threshold : float, optional
        Threshold for anomaly detection
        
    Returns:
    --------
    ndarray
        Boolean mask where True indicates anomaly
    """
    data = np.asarray(data)
    
    if data.size == 0:
        raise ValueError("Data is empty")
    
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    
    if method == 'zscore':
        z_scores = np.abs(stats.zscore(data))
        return z_scores > threshold
    
    elif method == 'iqr':
        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1
        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr
        return (data < lower_bound) | (data > upper_bound)
    
    else:
        raise ValueError(f"Unknown method: {method}")


def moving_statistics(data, window_size=10):
    """
    Compute moving statistics over a window.
    
    Parameters:
    -----------
    data : array_like
        Input data
    window_size : int, optional
        Size of the moving window
        
    Returns:
    --------
    dict
        Dictionary with 'mean', 'std', 'min', 'max' arrays
    """
    data = np.asarray(data)
    
    if data.size == 0:
        raise ValueError("Data is empty")
    
    if window_size < 1:
        raise ValueError("Window size must be at least 1")
    
    if window_size > len(data):
        raise ValueError("Window size cannot exceed data length")
    
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Use convolution for efficient moving statistics
    kernel = np.ones(window_size) / window_size
    
    moving_mean = np.convolve(data, kernel, mode='valid')
    
    # Moving std requires more computation
    moving_var = np.convolve(data**2, kernel, mode='valid') - moving_mean**2
    moving_std = np.sqrt(np.maximum(moving_var, 0))
    
    # Moving min/max using sliding window
    moving_min = np.array([np.min(data[i:i+window_size]) 
                           for i in range(len(data) - window_size + 1)])
    moving_max = np.array([np.max(data[i:i+window_size]) 
                           for i in range(len(data) - window_size + 1)])
    
    return {
        'mean': moving_mean,
        'std': moving_std,
        'min': moving_min,
        'max': moving_max
    }


def resample_timeseries(time, data, new_sampling_rate, method='linear'):
    """
    Resample time series data to a new sampling rate.
    
    Parameters:
    -----------
    time : array_like
        Time stamps
    data : array_like
        Data values
    new_sampling_rate : float
        Target sampling rate in Hz
    method : str, optional
        Interpolation method ('linear', 'cubic', 'nearest')
        
    Returns:
    --------
    new_time : ndarray
        New time stamps
    new_data : ndarray
        Resampled data
    """
    time = np.asarray(time)
    data = np.asarray(data)
    
    if time.size == 0 or data.size == 0:
        raise ValueError("Time or data is empty")
    
    if len(time) != len(data):
        raise ValueError("Time and data must have same length")
    
    if new_sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive")
    
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    
    duration = time[-1] - time[0]
    num_samples = int(duration * new_sampling_rate) + 1
    
    new_time = np.linspace(time[0], time[-1], num_samples)
    
    if method == 'linear':
        new_data = np.interp(new_time, time, data)
    else:
        from scipy.interpolate import interp1d
        f = interp1d(time, data, kind=method, fill_value='extrapolate')
        new_data = f(new_time)
    
    return new_time, new_data


def detect_outliers(data, method='zscore', threshold=3.0):
    """
    Detect outliers in data.
    
    Parameters:
    -----------
    data : array_like
        Input data
    method : str, optional
        Detection method ('zscore', 'iqr', 'modified_zscore')
    threshold : float, optional
        Threshold for outlier detection
        
    Returns:
    --------
    outlier_indices : ndarray
        Indices of outlier points
    outlier_values : ndarray
        Values of outliers
    """
    data = np.asarray(data)
    
    if data.size == 0:
        raise ValueError("Data is empty")
    
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    
    if method == 'zscore':
        z_scores = np.abs(stats.zscore(data))
        mask = z_scores > threshold
    
    elif method == 'modified_zscore':
        median = np.median(data)
        mad = np.median(np.abs(data - median))
        modified_z_scores = 0.6745 * (data - median) / mad if mad != 0 else np.zeros_like(data)
        mask = np.abs(modified_z_scores) > threshold
    
    elif method == 'iqr':
        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr
        mask = (data < lower) | (data > upper)
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    indices = np.where(mask)[0]
    return indices, data[indices]


def correlation_analysis(data1, data2):
    """
    Compute correlation between two sensor data streams.
    
    Parameters:
    -----------
    data1 : array_like
        First data stream
    data2 : array_like
        Second data stream
        
    Returns:
    --------
    dict
        Correlation statistics
    """
    data1 = np.asarray(data1)
    data2 = np.asarray(data2)
    
    if data1.size == 0 or data2.size == 0:
        raise ValueError("Data is empty")
    
    if len(data1) != len(data2):
        raise ValueError("Data streams must have same length")
    
    data1 = np.nan_to_num(data1, nan=0.0, posinf=0.0, neginf=0.0)
    data2 = np.nan_to_num(data2, nan=0.0, posinf=0.0, neginf=0.0)
    
    pearson_r, pearson_p = stats.pearsonr(data1, data2)
    spearman_r, spearman_p = stats.spearmanr(data1, data2)
    
    return {
        'pearson_r': pearson_r,
        'pearson_p_value': pearson_p,
        'spearman_r': spearman_r,
        'spearman_p_value': spearman_p,
        'covariance': np.cov(data1, data2)[0, 1]
    }


def energy_consumption_analysis(power_data, time_interval=1.0, cost_per_kwh=0.12):
    """
    Analyze energy consumption from power measurements.
    
    Parameters:
    -----------
    power_data : array_like
        Power measurements in Watts
    time_interval : float, optional
        Time between samples in hours
    cost_per_kwh : float, optional
        Energy cost per kWh
        
    Returns:
    --------
    dict
        Energy consumption statistics
    """
    power_data = np.asarray(power_data)
    
    if power_data.size == 0:
        raise ValueError("Power data is empty")
    
    if time_interval <= 0:
        raise ValueError("Time interval must be positive")
    
    if cost_per_kwh < 0:
        raise ValueError("Cost per kWh cannot be negative")
    
    power_data = np.nan_to_num(power_data, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Convert to kW
    power_kw = power_data / 1000
    
    # Energy in kWh (power * time)
    energy_kwh = np.sum(power_kw) * time_interval
    
    # Cost
    total_cost = energy_kwh * cost_per_kwh
    
    return {
        'total_energy_kwh': energy_kwh,
        'average_power_w': np.mean(power_data),
        'peak_power_w': np.max(power_data),
        'min_power_w': np.min(power_data),
        'total_cost': total_cost,
        'duration_hours': len(power_data) * time_interval
    }


def predictive_maintenance_score(sensor_data, thresholds):
    """
    Calculate a predictive maintenance score based on sensor thresholds.
    
    Parameters:
    -----------
    sensor_data : dict
        Dictionary of sensor name to data array
    thresholds : dict
        Dictionary of sensor name to (warning, critical) thresholds
        
    Returns:
    --------
    dict
        Maintenance scores and recommendations
    """
    if not sensor_data:
        raise ValueError("Sensor data is empty")
    
    scores = {}
    overall_score = 100
    alerts = []
    
    for sensor_name, data in sensor_data.items():
        data = np.asarray(data)
        
        if data.size == 0:
            continue
            
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        
        if sensor_name not in thresholds:
            continue
            
        warning_thresh, critical_thresh = thresholds[sensor_name]
        current_value = data[-1]  # Most recent value
        
        # Calculate score for this sensor
        if current_value >= critical_thresh:
            sensor_score = 0
            alerts.append(f"CRITICAL: {sensor_name} = {current_value:.2f}")
        elif current_value >= warning_thresh:
            sensor_score = 50
            alerts.append(f"WARNING: {sensor_name} = {current_value:.2f}")
        else:
            # Linear interpolation between 50 and 100
            sensor_score = 50 + 50 * (critical_thresh - current_value) / (critical_thresh - warning_thresh)
            sensor_score = min(100, max(50, sensor_score))
        
        scores[sensor_name] = {
            'score': sensor_score,
            'current_value': current_value,
            'trend': 'increasing' if len(data) > 1 and data[-1] > data[-2] else 'decreasing'
        }
        
        overall_score = min(overall_score, sensor_score)
    
    # Determine maintenance recommendation
    if overall_score >= 80:
        recommendation = "Normal operation - routine maintenance"
    elif overall_score >= 50:
        recommendation = "Schedule maintenance soon"
    else:
        recommendation = "URGENT: Immediate maintenance required"
    
    return {
        'overall_score': overall_score,
        'sensor_scores': scores,
        'alerts': alerts,
        'recommendation': recommendation
    }
