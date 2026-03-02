"""
Satellite link calculations with robust error handling.
"""

import numpy as np


def free_space_path_loss_sat(freq_hz, distance_km):
    """
    Calculate Free Space Path Loss for satellite links.
    
    Formula: FSPL(dB) = 20*log10(distance_m) + 20*log10(freq_hz) - 147.55
    
    Parameters:
    -----------
    freq_hz : float
        Frequency in Hz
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
    if freq_hz <= 0:
        raise ValueError(f"Frequency must be positive, got {freq_hz}")
    if distance_km <= 0:
        raise ValueError(f"Distance must be positive, got {distance_km}")
    
    distance_m = distance_km * 1000
    return 20 * np.log10(distance_m) + 20 * np.log10(freq_hz) - 147.55


def slant_range(elevation_angle_deg, satellite_altitude_km, earth_radius_km=6371):
    """
    Calculate slant range to a satellite.
    
    Parameters:
    -----------
    elevation_angle_deg : float
        Elevation angle in degrees (0-90)
    satellite_altitude_km : float
        Satellite altitude above Earth surface in km
    earth_radius_km : float, optional
        Earth radius in km. Default is 6371
        
    Returns:
    --------
    float
        Slant range in km
        
    Raises:
    -------
    ValueError
        If parameters are invalid
    """
    if not 0 <= elevation_angle_deg <= 90:
        raise ValueError(f"Elevation angle must be between 0 and 90 degrees, got {elevation_angle_deg}")
    if satellite_altitude_km <= 0:
        raise ValueError(f"Satellite altitude must be positive, got {satellite_altitude_km}")
    if earth_radius_km <= 0:
        raise ValueError(f"Earth radius must be positive, got {earth_radius_km}")
    
    # Convert to radians
    elev_rad = np.radians(elevation_angle_deg)
    
    # Geometric calculation
    Re = earth_radius_km
    h = satellite_altitude_km
    
    # Using law of cosines
    cos_elev = np.cos(elev_rad)
    sin_elev = np.sin(elev_rad)
    
    # Slant range formula
    slant = np.sqrt((Re + h)**2 - (Re * cos_elev)**2) - Re * sin_elev
    
    return slant


def doppler_shift(freq_hz, velocity_ms, speed_of_light=299792458):
    """
    Calculate Doppler shift for moving satellite.
    
    Parameters:
    -----------
    freq_hz : float
        Transmit frequency in Hz
    velocity_ms : float
        Relative velocity in m/s (positive for approaching)
    speed_of_light : float, optional
        Speed of light in m/s. Default is 299792458
        
    Returns:
    --------
    float
        Doppler shift in Hz
        
    Raises:
    -------
    ValueError
        If frequency is not positive
    """
    if freq_hz <= 0:
        raise ValueError(f"Frequency must be positive, got {freq_hz}")
    
    # Doppler formula: delta_f = (v/c) * f
    return (velocity_ms / speed_of_light) * freq_hz


def satellite_link_budget(tx_power_dbw, tx_gain_db, rx_gain_db, path_loss_db,
                          rx_system_noise_temp_k, bandwidth_hz, 
                          implementation_loss_db=1, atmospheric_loss_db=0.5):
    """
    Calculate complete satellite link budget.
    
    Parameters:
    -----------
    tx_power_dbw : float
        Transmit power in dBW
    tx_gain_db : float
        Transmit antenna gain in dBi
    rx_gain_db : float
        Receive antenna gain in dBi
    path_loss_db : float
        Free space path loss in dB
    rx_system_noise_temp_k : float
        System noise temperature in Kelvin
    bandwidth_hz : float
        Bandwidth in Hz
    implementation_loss_db : float, optional
        Implementation losses in dB. Default is 1
    atmospheric_loss_db : float, optional
        Atmospheric losses in dB. Default is 0.5
        
    Returns:
    --------
    dict
        Complete link budget analysis
    """
    if rx_system_noise_temp_k <= 0:
        raise ValueError(f"Noise temperature must be positive, got {rx_system_noise_temp_k}")
    if bandwidth_hz <= 0:
        raise ValueError(f"Bandwidth must be positive, got {bandwidth_hz}")
    
    # Constants
    k_dbw = -228.6  # Boltzmann constant in dBW/K/Hz
    
    # Calculate C/N0
    cn0 = tx_power_dbw + tx_gain_db + rx_gain_db - path_loss_db - \
          atmospheric_loss_db - implementation_loss_db - \
          (10 * np.log10(rx_system_noise_temp_k) + k_dbw)
    
    # Calculate C/N
    cn = cn0 - 10 * np.log10(bandwidth_hz)
    
    # Calculate Eb/N0 (assuming 1 bit/s/Hz for simplicity)
    eb_n0 = cn0 - 10 * np.log10(bandwidth_hz)
    
    return {
        'transmit_power_dbw': tx_power_dbw,
        'tx_gain_db': tx_gain_db,
        'rx_gain_db': rx_gain_db,
        'path_loss_db': path_loss_db,
        'atmospheric_loss_db': atmospheric_loss_db,
        'implementation_loss_db': implementation_loss_db,
        'cn0_db_hz': cn0,
        'cn_db': cn,
        'eb_n0_db': eb_n0,
        'system_noise_temp_k': rx_system_noise_temp_k,
        'bandwidth_hz': bandwidth_hz
    }


def orbital_velocity(altitude_km, earth_radius_km=6371):
    """
    Calculate orbital velocity of a circular orbit.
    
    Parameters:
    -----------
    altitude_km : float
        Altitude above Earth surface in km
    earth_radius_km : float, optional
        Earth radius in km. Default is 6371
        
    Returns:
    --------
    float
        Orbital velocity in m/s
        
    Raises:
    -------
    ValueError
        If altitude is negative
    """
    if altitude_km < 0:
        raise ValueError(f"Altitude cannot be negative, got {altitude_km}")
    
    G = 6.674e-11  # Gravitational constant
    M = 5.972e24   # Earth mass in kg
    
    r = (earth_radius_km + altitude_km) * 1000  # Convert to meters
    return np.sqrt(G * M / r)


def orbital_period(altitude_km, earth_radius_km=6371):
    """
    Calculate orbital period of a circular orbit.
    
    Parameters:
    -----------
    altitude_km : float
        Altitude above Earth surface in km
    earth_radius_km : float, optional
        Earth radius in km. Default is 6371
        
    Returns:
    --------
    float
        Orbital period in minutes
        
    Raises:
    -------
    ValueError
        If altitude is negative
    """
    if altitude_km < 0:
        raise ValueError(f"Altitude cannot be negative, got {altitude_km}")
    
    G = 6.674e-11  # Gravitational constant
    M = 5.972e24   # Earth mass in kg
    
    r = (earth_radius_km + altitude_km) * 1000  # Convert to meters
    period_s = 2 * np.pi * np.sqrt(r**3 / (G * M))
    return period_s / 60  # Convert to minutes


def look_angles(gs_lat, gs_lon, sat_lat, sat_lon, sat_alt_km):
    """
    Calculate antenna look angles to satellite.
    
    Parameters:
    -----------
    gs_lat : float
        Ground station latitude in degrees (-90 to 90)
    gs_lon : float
        Ground station longitude in degrees (-180 to 180)
    sat_lat : float
        Satellite latitude in degrees
    sat_lon : float
        Satellite longitude in degrees
    sat_alt_km : float
        Satellite altitude in km
        
    Returns:
    --------
    dict
        Azimuth and elevation angles in degrees
    """
    if not -90 <= gs_lat <= 90:
        raise ValueError(f"Ground station latitude must be between -90 and 90, got {gs_lat}")
    if not -180 <= gs_lon <= 180:
        raise ValueError(f"Ground station longitude must be between -180 and 180, got {gs_lon}")
    if sat_alt_km <= 0:
        raise ValueError(f"Satellite altitude must be positive, got {sat_alt_km}")
    
    # Convert to radians
    gs_lat_rad = np.radians(gs_lat)
    gs_lon_rad = np.radians(gs_lon)
    sat_lat_rad = np.radians(sat_lat)
    sat_lon_rad = np.radians(sat_lon)
    
    # Calculate differences
    d_lon = sat_lon_rad - gs_lon_rad
    
    # Elevation angle calculation (simplified)
    Re = 6371  # Earth radius in km
    r = Re + sat_alt_km
    
    # Cosine of central angle
    cos_central = np.sin(gs_lat_rad) * np.sin(sat_lat_rad) + \
                  np.cos(gs_lat_rad) * np.cos(sat_lat_rad) * np.cos(d_lon)
    central_angle = np.arccos(np.clip(cos_central, -1, 1))
    
    # Slant range
    slant = np.sqrt(Re**2 + r**2 - 2 * Re * r * cos_central)
    
    # Elevation
    sin_elev = (r * np.sin(central_angle)) / slant
    elevation = np.degrees(np.arcsin(np.clip(sin_elev, -1, 1)))
    
    # Azimuth calculation
    y = np.sin(d_lon)
    x = np.cos(gs_lat_rad) * np.tan(sat_lat_rad) - np.sin(gs_lat_rad) * np.cos(d_lon)
    azimuth = np.degrees(np.arctan2(y, x))
    
    # Normalize azimuth to 0-360
    azimuth = (azimuth + 360) % 360
    
    return {
        'azimuth_deg': azimuth,
        'elevation_deg': elevation,
        'slant_range_km': slant,
        'central_angle_deg': np.degrees(central_angle)
    }
