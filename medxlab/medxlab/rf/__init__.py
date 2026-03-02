"""
RF Engineering Module for MedX Labs.

Provides tools for RF link budget analysis, satellite communications, SDR, and 5G calculations.
"""

from .linkbudget import (
    free_space_path_loss,
    link_budget,
    received_power,
    fade_margin,
)

from .satellite import (
    free_space_path_loss_sat,
    satellite_link_budget,
    slant_range,
    doppler_shift,
)

from .sdr import (
    bandpass_filter,
    demodulate_fm,
    frequency_shift,
    decimate_signal,
    iq_imbalance_correction,
)

from ._5g import (
    fspl,
    snr_5g,
    path_loss_5g,
    capacity_5g,
    beamforming_gain,
)

__all__ = [
    # Link budget
    "free_space_path_loss",
    "link_budget",
    "received_power",
    "fade_margin",
    # Satellite
    "free_space_path_loss_sat",
    "satellite_link_budget",
    "slant_range",
    "doppler_shift",
    # SDR
    "bandpass_filter",
    "demodulate_fm",
    "frequency_shift",
    "decimate_signal",
    "iq_imbalance_correction",
    # 5G
    "fspl",
    "snr_5g",
    "path_loss_5g",
    "capacity_5g",
    "beamforming_gain",
]
