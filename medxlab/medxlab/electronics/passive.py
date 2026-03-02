"""
Passive component calculations with robust error handling.
"""

import numpy as np
import cmath


def ohms_law_voltage(I, R):
    """
    Calculate voltage from current and resistance (V = I * R).
    
    Parameters:
    -----------
    I : float
        Current in Amperes
    R : float
        Resistance in Ohms
        
    Returns:
    --------
    float
        Voltage in Volts
        
    Raises:
    -------
    ValueError
        If resistance is negative
    """
    if R < 0:
        raise ValueError(f"Resistance cannot be negative, got {R}")
    return I * R


def ohms_law_current(V, R):
    """
    Calculate current from voltage and resistance (I = V / R).
    
    Parameters:
    -----------
    V : float
        Voltage in Volts
    R : float
        Resistance in Ohms
        
    Returns:
    --------
    float
        Current in Amperes
        
    Raises:
    -------
    ValueError
        If resistance is zero or negative
    """
    if R <= 0:
        raise ValueError(f"Resistance must be positive, got {R}")
    return V / R


def ohms_law_resistance(V, I):
    """
    Calculate resistance from voltage and current (R = V / I).
    
    Parameters:
    -----------
    V : float
        Voltage in Volts
    I : float
        Current in Amperes
        
    Returns:
    --------
    float
        Resistance in Ohms
        
    Raises:
    -------
    ValueError
        If current is zero
    """
    if I == 0:
        raise ValueError("Current cannot be zero for resistance calculation")
    return V / I


def capacitor_reactance(freq, C):
    """
    Calculate capacitive reactance (Xc = 1 / (2 * pi * f * C)).
    
    Parameters:
    -----------
    freq : float
        Frequency in Hz
    C : float
        Capacitance in Farads
        
    Returns:
    --------
    float
        Reactance in Ohms
        
    Raises:
    -------
    ValueError
        If frequency or capacitance is not positive
    """
    if freq <= 0:
        raise ValueError(f"Frequency must be positive, got {freq}")
    if C <= 0:
        raise ValueError(f"Capacitance must be positive, got {C}")
    return 1 / (2 * np.pi * freq * C)


def inductor_reactance(freq, L):
    """
    Calculate inductive reactance (Xl = 2 * pi * f * L).
    
    Parameters:
    -----------
    freq : float
        Frequency in Hz
    L : float
        Inductance in Henrys
        
    Returns:
    --------
    float
        Reactance in Ohms
        
    Raises:
    -------
    ValueError
        If frequency or inductance is not positive
    """
    if freq <= 0:
        raise ValueError(f"Frequency must be positive, got {freq}")
    if L <= 0:
        raise ValueError(f"Inductance must be positive, got {L}")
    return 2 * np.pi * freq * L


def impedance_series(*impedances):
    """
    Calculate total impedance of series-connected components.
    
    Parameters:
    -----------
    *impedances : complex or float
        Variable number of impedances in Ohms
        
    Returns:
    --------
    complex
        Total series impedance
    """
    if not impedances:
        raise ValueError("At least one impedance must be provided")
    
    total = 0
    for z in impedances:
        total += complex(z)
    return total


def impedance_parallel(*impedances):
    """
    Calculate total impedance of parallel-connected components.
    
    Parameters:
    -----------
    *impedances : complex or float
        Variable number of impedances in Ohms
        
    Returns:
    --------
    complex
        Total parallel impedance
        
    Raises:
    -------
    ValueError
        If any impedance is zero
    """
    if not impedances:
        raise ValueError("At least one impedance must be provided")
    
    admittance_sum = 0
    for z in impedances:
        z = complex(z)
        if z == 0:
            raise ValueError("Impedance cannot be zero in parallel combination")
        admittance_sum += 1 / z
    
    return 1 / admittance_sum


def rc_time_constant(R, C):
    """
    Calculate RC time constant (tau = R * C).
    
    Parameters:
    -----------
    R : float
        Resistance in Ohms
    C : float
        Capacitance in Farads
        
    Returns:
    --------
    float
        Time constant in seconds
        
    Raises:
    -------
    ValueError
        If R or C is not positive
    """
    if R <= 0:
        raise ValueError(f"Resistance must be positive, got {R}")
    if C <= 0:
        raise ValueError(f"Capacitance must be positive, got {C}")
    return R * C


def rl_time_constant(R, L):
    """
    Calculate RL time constant (tau = L / R).
    
    Parameters:
    -----------
    R : float
        Resistance in Ohms
    L : float
        Inductance in Henrys
        
    Returns:
    --------
    float
        Time constant in seconds
        
    Raises:
    -------
    ValueError
        If R is not positive or L is not positive
    """
    if R <= 0:
        raise ValueError(f"Resistance must be positive, got {R}")
    if L <= 0:
        raise ValueError(f"Inductance must be positive, got {L}")
    return L / R


def resonant_frequency(L, C):
    """
    Calculate resonant frequency of LC circuit (f = 1 / (2 * pi * sqrt(L * C))).
    
    Parameters:
    -----------
    L : float
        Inductance in Henrys
    C : float
        Capacitance in Farads
        
    Returns:
    --------
    float
        Resonant frequency in Hz
        
    Raises:
    -------
    ValueError
        If L or C is not positive
    """
    if L <= 0:
        raise ValueError(f"Inductance must be positive, got {L}")
    if C <= 0:
        raise ValueError(f"Capacitance must be positive, got {C}")
    return 1 / (2 * np.pi * np.sqrt(L * C))


def quality_factor(L, C, R):
    """
    Calculate quality factor of RLC circuit.
    
    Parameters:
    -----------
    L : float
        Inductance in Henrys
    C : float
        Capacitance in Farads
    R : float
        Resistance in Ohms
        
    Returns:
    --------
    float
        Quality factor (Q)
        
    Raises:
    -------
    ValueError
        If any parameter is not positive
    """
    if L <= 0:
        raise ValueError(f"Inductance must be positive, got {L}")
    if C <= 0:
        raise ValueError(f"Capacitance must be positive, got {C}")
    if R <= 0:
        raise ValueError(f"Resistance must be positive, got {R}")
    
    return (1 / R) * np.sqrt(L / C)


def voltage_divider(V_in, R1, R2):
    """
    Calculate output voltage of a voltage divider.
    
    Parameters:
    -----------
    V_in : float
        Input voltage in Volts
    R1 : float
        Top resistor in Ohms
    R2 : float
        Bottom resistor in Ohms
        
    Returns:
    --------
    float
        Output voltage in Volts
        
    Raises:
    -------
    ValueError
        If resistances are not positive
    """
    if R1 <= 0:
        raise ValueError(f"R1 must be positive, got {R1}")
    if R2 <= 0:
        raise ValueError(f"R2 must be positive, got {R2}")
    return V_in * (R2 / (R1 + R2))


def current_divider(I_in, R1, R2):
    """
    Calculate current through R2 in a current divider.
    
    Parameters:
    -----------
    I_in : float
        Input current in Amperes
    R1 : float
        Parallel resistor 1 in Ohms
    R2 : float
        Parallel resistor 2 in Ohms
        
    Returns:
    --------
    float
        Current through R2 in Amperes
        
    Raises:
    -------
    ValueError
        If resistances are not positive
    """
    if R1 <= 0:
        raise ValueError(f"R1 must be positive, got {R1}")
    if R2 <= 0:
        raise ValueError(f"R2 must be positive, got {R2}")
    return I_in * (R1 / (R1 + R2))


def power_dc(V, I):
    """
    Calculate DC power (P = V * I).
    
    Parameters:
    -----------
    V : float
        Voltage in Volts
    I : float
        Current in Amperes
        
    Returns:
    --------
    float
        Power in Watts
    """
    return V * I


def power_ac(V_rms, I_rms, power_factor=1.0):
    """
    Calculate AC real power.
    
    Parameters:
    -----------
    V_rms : float
        RMS voltage in Volts
    I_rms : float
        RMS current in Amperes
    power_factor : float, optional
        Power factor (0 to 1). Default is 1.0
        
    Returns:
    --------
    float
        Real power in Watts
        
    Raises:
    -------
    ValueError
        If power factor is outside [0, 1]
    """
    if not 0 <= power_factor <= 1:
        raise ValueError(f"Power factor must be between 0 and 1, got {power_factor}")
    return V_rms * I_rms * power_factor


def apparent_power(V_rms, I_rms):
    """
    Calculate AC apparent power (S = V_rms * I_rms).
    
    Parameters:
    -----------
    V_rms : float
        RMS voltage in Volts
    I_rms : float
        RMS current in Amperes
        
    Returns:
    --------
    float
        Apparent power in VA
    """
    return V_rms * I_rms


def reactive_power(V_rms, I_rms, power_factor):
    """
    Calculate AC reactive power.
    
    Parameters:
    -----------
    V_rms : float
        RMS voltage in Volts
    I_rms : float
        RMS current in Amperes
    power_factor : float
        Power factor (0 to 1)
        
    Returns:
    --------
    float
        Reactive power in VAR
    """
    if not 0 <= power_factor <= 1:
        raise ValueError(f"Power factor must be between 0 and 1, got {power_factor}")
    apparent = V_rms * I_rms
    return apparent * np.sqrt(1 - power_factor**2)


def decibel_power(P_out, P_in):
    """
    Calculate power ratio in decibels.
    
    Parameters:
    -----------
    P_out : float
        Output power
    P_in : float
        Input power
        
    Returns:
    --------
    float
        Power ratio in dB
        
    Raises:
    -------
    ValueError
        If P_in is zero or negative
    """
    if P_in <= 0:
        raise ValueError(f"Input power must be positive, got {P_in}")
    if P_out <= 0:
        raise ValueError(f"Output power must be positive, got {P_out}")
    return 10 * np.log10(P_out / P_in)


def decibel_voltage(V_out, V_in):
    """
    Calculate voltage ratio in decibels.
    
    Parameters:
    -----------
    V_out : float
        Output voltage
    V_in : float
        Input voltage
        
    Returns:
    --------
    float
        Voltage ratio in dB
        
    Raises:
    -------
    ValueError
        If V_in is zero or negative
    """
    if V_in <= 0:
        raise ValueError(f"Input voltage must be positive, got {V_in}")
    if V_out <= 0:
        raise ValueError(f"Output voltage must be positive, got {V_out}")
    return 20 * np.log10(V_out / V_in)
