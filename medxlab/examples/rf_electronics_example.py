"""
MedX Labs - RF and Electronics Examples
=======================================

This example demonstrates RF link budget calculations, satellite communications,
and electronics circuit analysis.
"""

import numpy as np
import matplotlib.pyplot as plt

from medxlab.rf import (
    free_space_path_loss, link_budget, received_power, fade_margin,
    free_space_path_loss_sat, satellite_link_budget, slant_range, doppler_shift,
    orbital_velocity, orbital_period, look_angles
)

from medxlab.electronics import (
    ohms_law_voltage, ohms_law_current, ohms_law_resistance,
    capacitor_reactance, inductor_reactance, resonant_frequency,
    impedance_series, impedance_parallel, quality_factor,
    voltage_divider, current_divider, power_dc, power_ac
)


def example_rf_link_budget():
    """Example: RF Link Budget Analysis"""
    print("=" * 60)
    print("Example 1: RF Link Budget Analysis")
    print("=" * 60)
    
    # Scenario: WiFi link at 2.4 GHz over 10 km
    freq_mhz = 2400
    distance_km = 10
    
    # Calculate path loss
    pl = free_space_path_loss(freq_mhz, distance_km)
    print(f"\nWiFi Link Analysis (2.4 GHz, {distance_km} km)")
    print(f"Free Space Path Loss: {pl:.2f} dB")
    
    # Complete link budget
    budget = link_budget(
        tx_power_dbm=20,      # 100 mW
        tx_gain_db=15,        # Directional antenna
        rx_gain_db=15,        # Directional antenna
        path_loss_db=pl,
        rx_sensitivity_dbm=-85,
        cable_loss_db=2,
        fade_margin_db=15
    )
    
    print(f"\nLink Budget Summary:")
    print(f"  Transmit Power: {budget['transmit_power_dbm']} dBm")
    print(f"  TX Antenna Gain: {budget['tx_gain_db']} dBi")
    print(f"  RX Antenna Gain: {budget['rx_gain_db']} dBi")
    print(f"  Path Loss: {budget['path_loss_db']:.2f} dB")
    print(f"  Cable Loss: {budget['cable_loss_db']} dB")
    print(f"  Received Power: {budget['received_power_dbm']:.2f} dBm")
    print(f"  RX Sensitivity: {budget['rx_sensitivity_dbm']} dBm")
    print(f"  Link Margin: {budget['link_margin_db']:.2f} dB")
    print(f"  Fade Margin: {budget['fade_margin_db']} dB")
    print(f"  Available Fade Margin: {budget['available_fade_margin_db']:.2f} dB")
    print(f"  Status: {budget['status']}")
    
    # Plot link budget over distance
    distances = np.linspace(1, 50, 100)
    margins = []
    
    for d in distances:
        pl = free_space_path_loss(freq_mhz, d)
        budget = link_budget(
            tx_power_dbm=20, tx_gain_db=15, rx_gain_db=15,
            path_loss_db=pl, rx_sensitivity_dbm=-85,
            cable_loss_db=2, fade_margin_db=15
        )
        margins.append(budget['available_fade_margin_db'])
    
    plt.figure(figsize=(10, 5))
    plt.plot(distances, margins, 'b-', linewidth=2)
    plt.axhline(y=0, color='r', linestyle='--', label='Minimum required')
    plt.fill_between(distances, margins, 0, where=[m > 0 for m in margins], 
                     alpha=0.3, color='green', label='Link OK')
    plt.fill_between(distances, margins, 0, where=[m <= 0 for m in margins], 
                     alpha=0.3, color='red', label='Link Fail')
    plt.xlabel('Distance (km)')
    plt.ylabel('Available Fade Margin (dB)')
    plt.title(f'Link Budget vs Distance ({freq_mhz} MHz)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('rf_link_budget.png', dpi=150)
    print("\nPlot saved as 'rf_link_budget.png'")
    plt.close()


def example_satellite_link():
    """Example: Satellite Communications"""
    print("\n" + "=" * 60)
    print("Example 2: Satellite Link Analysis")
    print("=" * 60)
    
    # LEO satellite at 600 km altitude
    altitude_km = 600
    freq_ghz = 2.2  # S-band
    freq_hz = freq_ghz * 1e9
    
    # Calculate orbital parameters
    velocity = orbital_velocity(altitude_km)
    period = orbital_period(altitude_km)
    
    print(f"\nLEO Satellite Parameters:")
    print(f"  Altitude: {altitude_km} km")
    print(f"  Orbital Velocity: {velocity:.2f} m/s")
    print(f"  Orbital Period: {period:.2f} minutes")
    
    # Slant range at different elevation angles
    print(f"\nSlant Range vs Elevation Angle:")
    for elev in [90, 60, 30, 10, 0]:
        slant = slant_range(elev, altitude_km)
        pl = free_space_path_loss_sat(freq_hz, slant)
        print(f"  {elev}° elevation: {slant:.1f} km, Path Loss: {pl:.2f} dB")
    
    # Doppler shift at different velocities
    print(f"\nDoppler Shift at {freq_ghz} GHz:")
    for vel in [-7500, -5000, 0, 5000, 7500]:  # m/s
        doppler = doppler_shift(freq_hz, vel)
        print(f"  Velocity {vel:+.0f} m/s: {doppler:+.0f} Hz")
    
    # Look angles
    gs_lat, gs_lon = 40.7128, -74.0060  # New York City
    sat_lat, sat_lon = 40.8, -74.1  # Satellite position
    
    angles = look_angles(gs_lat, gs_lon, sat_lat, sat_lon, altitude_km)
    print(f"\nLook Angles (Ground Station at {gs_lat}°N, {gs_lon}°W):")
    print(f"  Azimuth: {angles['azimuth_deg']:.1f}°")
    print(f"  Elevation: {angles['elevation_deg']:.1f}°")
    print(f"  Slant Range: {angles['slant_range_km']:.1f} km")


def example_5g_calculations():
    """Example: 5G NR Calculations"""
    print("\n" + "=" * 60)
    print("Example 3: 5G NR Analysis")
    print("=" * 60)
    
    from medxlab.rf import (
        path_loss_5g, capacity_5g, beamforming_gain, 
        max_throughput, subcarrier_spacing
    )
    
    # 5G link parameters
    freq_ghz = 3.5  # C-band
    distance_m = 500
    bandwidth_mhz = 100
    
    print(f"\n5G Link Parameters:")
    print(f"  Frequency: {freq_ghz} GHz")
    print(f"  Distance: {distance_m} m")
    print(f"  Bandwidth: {bandwidth_mhz} MHz")
    
    # Path loss for different scenarios
    print(f"\nPath Loss Comparison:")
    for scenario in ['uma', 'umi', 'rma']:
        pl = path_loss_5g(freq_ghz, distance_m, scenario=scenario)
        print(f"  {scenario.upper()}: {pl:.2f} dB")
    
    # Capacity calculation
    snr_db = 20
    mimo_layers = 4
    capacity = capacity_5g(bandwidth_mhz * 1e6, snr_db, mimo_layers)
    
    print(f"\nChannel Capacity:")
    print(f"  SNR: {snr_db} dB")
    print(f"  MIMO Layers: {mimo_layers}")
    print(f"  Capacity: {capacity/1e9:.2f} Gbps")
    
    # Beamforming gain
    for num_antennas in [4, 8, 16, 32, 64]:
        gain = beamforming_gain(num_antennas)
        print(f"  Beamforming gain ({num_antennas} antennas): {gain:.2f} dB")
    
    # Maximum throughput
    throughput = max_throughput(
        bandwidth_mhz=100,
        modulation_bits=8,  # 256-QAM
        coding_rate=0.925,
        num_mimo_layers=4,
        overhead=0.14
    )
    print(f"\nMaximum Theoretical Throughput: {throughput:.2f} Mbps")
    
    # Subcarrier spacing
    print(f"\nSubcarrier Spacing:")
    for numerology in range(5):
        scs = subcarrier_spacing(numerology)
        print(f"  μ={numerology}: {scs/1000:.0f} kHz")


def example_electronics_circuits():
    """Example: Electronics Circuit Analysis"""
    print("\n" + "=" * 60)
    print("Example 4: Electronics Circuit Analysis")
    print("=" * 60)
    
    # Ohm's Law
    print(f"\nOhm's Law:")
    I = 0.5  # Amps
    R = 100  # Ohms
    V = ohms_law_voltage(I, R)
    print(f"  I = {I} A, R = {R} Ω → V = {V:.2f} V")
    
    V = 12  # Volts
    R = 4   # Ohms
    I = ohms_law_current(V, R)
    print(f"  V = {V} V, R = {R} Ω → I = {I:.2f} A")
    
    # Reactance
    print(f"\nReactance Calculations:")
    freq = 1000  # Hz
    C = 1e-6     # 1 µF
    L = 10e-3    # 10 mH
    
    Xc = capacitor_reactance(freq, C)
    Xl = inductor_reactance(freq, L)
    
    print(f"  At {freq} Hz:")
    print(f"    Capacitor ({C*1e6:.0f} µF): Xc = {Xc:.2f} Ω")
    print(f"    Inductor ({L*1e3:.0f} mH): Xl = {Xl:.2f} Ω")
    
    # Resonant frequency
    f_res = resonant_frequency(L, C)
    print(f"    LC Resonant Frequency: {f_res:.2f} Hz")
    
    # Quality factor
    R_circuit = 10  # Ohms
    Q = quality_factor(L, C, R_circuit)
    print(f"    Quality Factor (R={R_circuit}Ω): Q = {Q:.2f}")
    
    # Impedance
    print(f"\nImpedance Calculations:")
    z1 = 10 + 5j
    z2 = 20 - 8j
    z_series = impedance_series(z1, z2)
    z_parallel = impedance_parallel(z1, z2)
    
    print(f"  Z1 = {z1} Ω")
    print(f"  Z2 = {z2} Ω")
    print(f"  Series: Z = {z_series:.2f} Ω")
    print(f"  Parallel: Z = {z_parallel:.2f} Ω")
    
    # Voltage divider
    print(f"\nVoltage Divider:")
    Vin = 12  # Volts
    R1 = 1000  # 1 kΩ
    R2 = 2000  # 2 kΩ
    Vout = voltage_divider(Vin, R1, R2)
    print(f"  Vin = {Vin} V, R1 = {R1/1000:.1f} kΩ, R2 = {R2/1000:.1f} kΩ")
    print(f"  Vout = {Vout:.2f} V")
    
    # Power calculations
    print(f"\nPower Calculations:")
    V = 120  # Volts
    I = 5    # Amps
    
    P_dc = power_dc(V, I)
    print(f"  DC Power: {P_dc:.0f} W")
    
    pf = 0.85  # Power factor
    P_ac = power_ac(V/np.sqrt(2), I/np.sqrt(2), pf)
    print(f"  AC Real Power (PF={pf}): {P_ac:.0f} W")
    
    # Plot frequency response
    frequencies = np.logspace(1, 5, 1000)  # 10 Hz to 100 kHz
    Xc_vals = [capacitor_reactance(f, C) for f in frequencies]
    Xl_vals = [inductor_reactance(f, L) for f in frequencies]
    
    plt.figure(figsize=(10, 5))
    plt.semilogx(frequencies, Xc_vals, 'b-', label='Capacitive Reactance (Xc)', linewidth=2)
    plt.semilogx(frequencies, Xl_vals, 'r-', label='Inductive Reactance (Xl)', linewidth=2)
    plt.axvline(x=f_res, color='g', linestyle='--', label=f'Resonance ({f_res:.0f} Hz)')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Reactance (Ω)')
    plt.title('Capacitive vs Inductive Reactance')
    plt.grid(True, alpha=0.3, which='both')
    plt.legend()
    plt.tight_layout()
    plt.savefig('electronics_reactance.png', dpi=150)
    print("\nPlot saved as 'electronics_reactance.png'")
    plt.close()


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("MedX Labs - RF and Electronics Examples")
    print("=" * 60)
    
    example_rf_link_budget()
    example_satellite_link()
    example_5g_calculations()
    example_electronics_circuits()
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
