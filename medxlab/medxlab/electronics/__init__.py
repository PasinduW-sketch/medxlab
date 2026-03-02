"""
Electronics Calculations Module for MedX Labs.

Provides calculations for passive components, circuit analysis, and power electronics.
"""

from .passive import (
    ohms_law_voltage,
    ohms_law_current,
    ohms_law_resistance,
    capacitor_reactance,
    inductor_reactance,
    impedance_series,
    impedance_parallel,
    rc_time_constant,
    rl_time_constant,
    resonant_frequency,
    quality_factor,
    voltage_divider,
    current_divider,
    power_dc,
    power_ac,
)

__all__ = [
    "ohms_law_voltage",
    "ohms_law_current",
    "ohms_law_resistance",
    "capacitor_reactance",
    "inductor_reactance",
    "impedance_series",
    "impedance_parallel",
    "rc_time_constant",
    "rl_time_constant",
    "resonant_frequency",
    "quality_factor",
    "voltage_divider",
    "current_divider",
    "power_dc",
    "power_ac",
]
