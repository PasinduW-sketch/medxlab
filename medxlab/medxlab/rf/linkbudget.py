"""
RF Link Budget calculations with robust error handling.
"""

import numpy as np


def free_space_path_loss(freq_mhz, distance_km):
    """
    Calculate Free Space Path Loss (FSPL).
    
    Formula: FSPL(dB) = 32.44 + 20*log10(freq_MHz) + 20*log10(dist_km)
    
    Parameters:
    -----------
    freq_mhz : float
        Frequency in MHz
    distance_km : float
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
    if distance_km <= 0:
        raise ValueError(f"Distance must be positive, got {distance_km}")
    
    return 32.44 + 20 * np.log10(freq_mhz) + 20 * np.log10(distance_km)


def received_power(tx_power_dbm, tx_gain_db, rx_gain_db, path_loss_db, cable_loss_db=0):
    """
    Calculate received power using the link budget equation.
    
    Parameters:
    -----------
    tx_power_dbm : float
        Transmit power in dBm
    tx_gain_db : float
        Transmit antenna gain in dBi
    rx_gain_db : float
        Receive antenna gain in dBi
    path_loss_db : float
        Path loss in dB (positive value)
    cable_loss_db : float, optional
        Cable and connector losses in dB. Default is 0
        
    Returns:
    --------
    float
        Received power in dBm
    """
    # Link budget: Pr = Pt + Gt + Gr - Lp - Lc
    return tx_power_dbm + tx_gain_db + rx_gain_db - path_loss_db - cable_loss_db


def link_budget(tx_power_dbm, tx_gain_db, rx_gain_db, path_loss_db, 
                rx_sensitivity_dbm, cable_loss_db=0, fade_margin_db=10):
    """
    Calculate complete link budget with margin.
    
    Parameters:
    -----------
    tx_power_dbm : float
        Transmit power in dBm
    tx_gain_db : float
        Transmit antenna gain in dBi
    rx_gain_db : float
        Receive antenna gain in dBi
    path_loss_db : float
        Path loss in dB
    rx_sensitivity_dbm : float
        Receiver sensitivity in dBm
    cable_loss_db : float, optional
        Cable losses in dB. Default is 0
    fade_margin_db : float, optional
        Desired fade margin in dB. Default is 10
        
    Returns:
    --------
    dict
        Complete link budget analysis
    """
    rx_power = received_power(tx_power_dbm, tx_gain_db, rx_gain_db, 
                              path_loss_db, cable_loss_db)
    
    link_margin = rx_power - rx_sensitivity_dbm
    available_fade_margin = link_margin - fade_margin_db
    
    status = "PASS" if available_fade_margin >= 0 else "FAIL"
    
    return {
        'transmit_power_dbm': tx_power_dbm,
        'tx_gain_db': tx_gain_db,
        'rx_gain_db': rx_gain_db,
        'path_loss_db': path_loss_db,
        'cable_loss_db': cable_loss_db,
        'received_power_dbm': rx_power,
        'rx_sensitivity_dbm': rx_sensitivity_dbm,
        'link_margin_db': link_margin,
        'fade_margin_db': fade_margin_db,
        'available_fade_margin_db': available_fade_margin,
        'status': status
    }


def fade_margin(distance_km, freq_ghz, climate_factor=1.0):
    """
    Estimate required fade margin based on distance and frequency.
    
    Parameters:
    -----------
    distance_km : float
        Link distance in km
    freq_ghz : float
        Frequency in GHz
    climate_factor : float, optional
        Climate factor (0.5 for dry, 1.0 for temperate, 2.0 for tropical). Default is 1.0
        
    Returns:
    --------
    float
        Recommended fade margin in dB
        
    Raises:
    -------
    ValueError
        If parameters are not positive
    """
    if distance_km <= 0:
        raise ValueError(f"Distance must be positive, got {distance_km}")
    if freq_ghz <= 0:
        raise ValueError(f"Frequency must be positive, got {freq_ghz}")
    if climate_factor <= 0:
        raise ValueError(f"Climate factor must be positive, got {climate_factor}")
    
    # Simplified fade margin estimation
    base_margin = 10 + 0.1 * distance_km + 2 * np.log10(freq_ghz)
    return base_margin * climate_factor


def eirp(tx_power_dbm, tx_gain_db, cable_loss_db=0):
    """
    Calculate Effective Isotropic Radiated Power (EIRP).
    
    Parameters:
    -----------
    tx_power_dbm : float
        Transmit power in dBm
    tx_gain_db : float
        Transmit antenna gain in dBi
    cable_loss_db : float, optional
        Cable losses in dB. Default is 0
        
    Returns:
    --------
    float
        EIRP in dBm
    """
    return tx_power_dbm + tx_gain_db - cable_loss_db


def noise_floor(bandwidth_hz, noise_figure_db=0, temperature_k=290):
    """
    Calculate thermal noise floor.
    
    Parameters:
    -----------
    bandwidth_hz : float
        Bandwidth in Hz
    noise_figure_db : float, optional
        Receiver noise figure in dB. Default is 0
    temperature_k : float, optional
        Temperature in Kelvin. Default is 290 (room temp)
        
    Returns:
    --------
    float
        Noise floor in dBm
        
    Raises:
    -------
    ValueError
        If parameters are not positive
    """
    if bandwidth_hz <= 0:
        raise ValueError(f"Bandwidth must be positive, got {bandwidth_hz}")
    if temperature_k <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature_k}")
    
    k = 1.38e-23  # Boltzmann constant
    noise_power_dbm = 10 * np.log10(k * temperature_k * bandwidth_hz) + 30  # Convert to dBm
    return noise_power_dbm + noise_figure_db


def snr_received(rx_power_dbm, bandwidth_hz, noise_figure_db=0, temperature_k=290):
    """
    Calculate received SNR.
    
    Parameters:
    -----------
    rx_power_dbm : float
        Received power in dBm
    bandwidth_hz : float
        Bandwidth in Hz
    noise_figure_db : float, optional
        Receiver noise figure in dB. Default is 0
    temperature_k : float, optional
        Temperature in Kelvin. Default is 290
        
    Returns:
    --------
    float
        SNR in dB
    """
    nf = noise_floor(bandwidth_hz, noise_figure_db, temperature_k)
    return rx_power_dbm - nf
