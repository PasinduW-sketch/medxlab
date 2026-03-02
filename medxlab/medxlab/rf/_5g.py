"""
5G NR link calculations with robust error handling.
"""

import numpy as np
import warnings


def fspl(freq_mhz, dist_km):
    """
    Calculate Free Space Path Loss for 5G.
    
    Formula: FSPL(dB) = 32.44 + 20*log10(freq_MHz) + 20*log10(dist_km)
    
    Parameters:
    -----------
    freq_mhz : float
        Frequency in MHz
    dist_km : float
        Distance in kilometers
        
    Returns:
    --------
    float
        Path loss in dB
        
    Raises:
    -------
    ValueError
        If frequency or distance is not positive
    """
    if freq_mhz <= 0:
        raise ValueError(f"Frequency must be positive, got {freq_mhz}")
    if dist_km <= 0:
        raise ValueError(f"Distance must be positive, got {dist_km}")
    
    return 32.44 + 20 * np.log10(freq_mhz) + 20 * np.log10(dist_km)


def snr_5g(tx_power_dbm, path_loss_db, noise_dbm=-100, fading_margin_db=0):
    """
    Calculate SNR for 5G link.
    
    Parameters:
    -----------
    tx_power_dbm : float
        Transmit power in dBm
    path_loss_db : float
        Path loss in dB
    noise_dbm : float, optional
        Noise floor in dBm. Default is -100
    fading_margin_db : float, optional
        Fading margin in dB. Default is 0
        
    Returns:
    --------
    float
        SNR in dB
    """
    rx_power = tx_power_dbm - path_loss_db - fading_margin_db
    return rx_power - noise_dbm


def path_loss_5g(freq_ghz, distance_m, scenario='uma', h_bs=25, h_ut=1.5):
    """
    Calculate 5G NR path loss using 3GPP TR 38.901 models.
    
    Parameters:
    -----------
    freq_ghz : float
        Frequency in GHz
    distance_m : float
        Distance in meters
    scenario : str, optional
        Deployment scenario ('uma', 'umi', 'rma'). Default is 'uma' (Urban Macro)
    h_bs : float, optional
        Base station height in meters. Default is 25
    h_ut : float, optional
        User terminal height in meters. Default is 1.5
        
    Returns:
    --------
    float
        Path loss in dB
        
    Raises:
    -------
    ValueError
        If parameters are invalid
    """
    if freq_ghz <= 0:
        raise ValueError(f"Frequency must be positive, got {freq_ghz}")
    if distance_m <= 0:
        raise ValueError(f"Distance must be positive, got {distance_m}")
    
    fc = freq_ghz
    d = distance_m / 1000  # Convert to km for some formulas
    
    if scenario == 'uma':  # Urban Macro
        # Simplified UMa LOS model
        pl = 28.0 + 22 * np.log10(d) + 20 * np.log10(fc)
        
    elif scenario == 'umi':  # Urban Micro
        # Simplified UMi LOS model
        pl = 32.4 + 21 * np.log10(d) + 20 * np.log10(fc)
        
    elif scenario == 'rma':  # Rural Macro
        # Simplified RMa LOS model
        pl = 20.0 + 31.9 * np.log10(d) + 20 * np.log10(fc)
        
    else:
        raise ValueError(f"Unknown scenario: {scenario}. Use 'uma', 'umi', or 'rma'")
    
    return pl


def capacity_5g(bandwidth_hz, snr_db, num_mimo_layers=1):
    """
    Calculate 5G channel capacity using Shannon-Hartley theorem.
    
    Parameters:
    -----------
    bandwidth_hz : float
        Channel bandwidth in Hz
    snr_db : float
        Signal-to-noise ratio in dB
    num_mimo_layers : int, optional
        Number of MIMO layers. Default is 1
        
    Returns:
    --------
    float
        Channel capacity in bits per second
        
    Raises:
    -------
    ValueError
        If bandwidth is not positive or MIMO layers < 1
    """
    if bandwidth_hz <= 0:
        raise ValueError(f"Bandwidth must be positive, got {bandwidth_hz}")
    
    if num_mimo_layers < 1:
        raise ValueError(f"Number of MIMO layers must be at least 1, got {num_mimo_layers}")
    
    # Convert SNR from dB to linear
    snr_linear = 10 ** (snr_db / 10)
    
    # Shannon capacity: C = B * log2(1 + SNR)
    capacity = bandwidth_hz * np.log2(1 + snr_linear)
    
    # Account for MIMO
    capacity *= num_mimo_layers
    
    return capacity


def beamforming_gain(num_antennas, efficiency=0.8):
    """
    Calculate theoretical beamforming gain.
    
    Parameters:
    -----------
    num_antennas : int
        Number of antenna elements
    efficiency : float, optional
        Beamforming efficiency (0 to 1). Default is 0.8
        
    Returns:
    --------
    float
        Beamforming gain in dB
        
    Raises:
    -------
    ValueError
        If parameters are invalid
    """
    if num_antennas < 1:
        raise ValueError(f"Number of antennas must be at least 1, got {num_antennas}")
    
    if not 0 < efficiency <= 1:
        raise ValueError(f"Efficiency must be between 0 and 1, got {efficiency}")
    
    # Theoretical gain: 10*log10(N) with efficiency factor
    gain = 10 * np.log10(num_antennas * efficiency)
    
    return gain


def subcarrier_spacing(numerology=0):
    """
    Get 5G NR subcarrier spacing for a given numerology.
    
    Parameters:
    -----------
    numerology : int, optional
        Numerology (0-4). Default is 0 (15 kHz)
        
    Returns:
    --------
    float
        Subcarrier spacing in Hz
        
    Raises:
    -------
    ValueError
        If numerology is out of range
    """
    if not 0 <= numerology <= 4:
        raise ValueError(f"Numerology must be between 0 and 4, got {numerology}")
    
    # 5G NR subcarrier spacing: 15 kHz * 2^numerology
    return 15000 * (2 ** numerology)


def slot_duration(numerology=0):
    """
    Get 5G NR slot duration for a given numerology.
    
    Parameters:
    -----------
    numerology : int, optional
        Numerology (0-4). Default is 0
        
    Returns:
    --------
    float
        Slot duration in milliseconds
    """
    if not 0 <= numerology <= 4:
        raise ValueError(f"Numerology must be between 0 and 4, got {numerology}")
    
    # Slot duration: 1 ms / 2^numerology
    return 1.0 / (2 ** numerology)


def max_throughput(bandwidth_mhz, modulation_bits=8, coding_rate=0.925, 
                   num_mimo_layers=4, overhead=0.14):
    """
    Estimate maximum 5G throughput.
    
    Parameters:
    -----------
    bandwidth_mhz : float
        Channel bandwidth in MHz
    modulation_bits : int, optional
        Bits per symbol (4=QPSK, 6=16QAM, 8=64QAM, 10=256QAM). Default is 8
    coding_rate : float, optional
        Coding rate (0-1). Default is 0.925
    num_mimo_layers : int, optional
        Number of MIMO layers. Default is 4
    overhead : float, optional
        Control overhead fraction. Default is 0.14
        
    Returns:
    --------
    float
        Maximum throughput in Mbps
        
    Raises:
    -------
    ValueError
        If parameters are invalid
    """
    if bandwidth_mhz <= 0:
        raise ValueError(f"Bandwidth must be positive, got {bandwidth_mhz}")
    
    if not 0 < coding_rate <= 1:
        raise ValueError(f"Coding rate must be between 0 and 1, got {coding_rate}")
    
    if num_mimo_layers < 1:
        raise ValueError(f"Number of MIMO layers must be at least 1, got {num_mimo_layers}")
    
    # Approximate number of resource blocks
    # Roughly 1 RB per 180 kHz
    num_rb = int(bandwidth_mhz * 1000 / 180)
    
    # Symbols per slot (approximate)
    symbols_per_slot = 14
    
    # Slots per second for numerology 0 (15 kHz)
    slots_per_second = 1000
    
    # Throughput calculation
    # Throughput = N_RB * N_sym * N_bits * R * N_layers * (1 - overhead)
    throughput_bps = (num_rb * 12 *  # 12 subcarriers per RB
                      symbols_per_slot * 
                      modulation_bits * 
                      coding_rate * 
                      num_mimo_layers * 
                      slots_per_second * 
                      (1 - overhead))
    
    return throughput_bps / 1e6  # Convert to Mbps


def latency_estimate(transmission_time_ms, processing_time_ms=1, 
                     propagation_time_ms=5, queuing_time_ms=0):
    """
    Estimate 5G end-to-end latency.
    
    Parameters:
    -----------
    transmission_time_ms : float
        Transmission time in milliseconds
    processing_time_ms : float, optional
        Processing time in milliseconds. Default is 1
    propagation_time_ms : float, optional
        Propagation time in milliseconds. Default is 5
    queuing_time_ms : float, optional
        Queuing delay in milliseconds. Default is 0
        
    Returns:
    --------
    float
        Total latency in milliseconds
    """
    return transmission_time_ms + processing_time_ms + propagation_time_ms + queuing_time_ms
