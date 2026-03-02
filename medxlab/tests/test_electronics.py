"""
Tests for electronics module.
"""

import numpy as np
import pytest

from medxlab.electronics import (
    ohms_law_voltage, ohms_law_current, ohms_law_resistance,
    capacitor_reactance, inductor_reactance, resonant_frequency,
    impedance_series, impedance_parallel, quality_factor,
    voltage_divider, current_divider, power_dc, power_ac
)


class TestOhmsLaw:
    """Test Ohm's Law functions."""
    
    def test_ohms_law_voltage(self):
        """Test voltage calculation."""
        V = ohms_law_voltage(I=2, R=100)
        assert V == 200
    
    def test_ohms_law_voltage_negative_r(self):
        """Test voltage with negative resistance."""
        with pytest.raises(ValueError):
            ohms_law_voltage(I=2, R=-100)
    
    def test_ohms_law_current(self):
        """Test current calculation."""
        I = ohms_law_current(V=200, R=100)
        assert I == 2
    
    def test_ohms_law_current_zero_r(self):
        """Test current with zero resistance."""
        with pytest.raises(ValueError):
            ohms_law_current(V=200, R=0)
    
    def test_ohms_law_resistance(self):
        """Test resistance calculation."""
        R = ohms_law_resistance(V=200, I=2)
        assert R == 100
    
    def test_ohms_law_resistance_zero_i(self):
        """Test resistance with zero current."""
        with pytest.raises(ValueError):
            ohms_law_resistance(V=200, I=0)


class TestReactance:
    """Test reactance calculations."""
    
    def test_capacitor_reactance(self):
        """Test capacitive reactance."""
        Xc = capacitor_reactance(freq=1000, C=1e-6)
        expected = 1 / (2 * np.pi * 1000 * 1e-6)
        assert np.isclose(Xc, expected)
    
    def test_capacitor_reactance_invalid_freq(self):
        """Test with invalid frequency."""
        with pytest.raises(ValueError):
            capacitor_reactance(freq=0, C=1e-6)
    
    def test_capacitor_reactance_invalid_c(self):
        """Test with invalid capacitance."""
        with pytest.raises(ValueError):
            capacitor_reactance(freq=1000, C=0)
    
    def test_inductor_reactance(self):
        """Test inductive reactance."""
        Xl = inductor_reactance(freq=1000, L=1e-3)
        expected = 2 * np.pi * 1000 * 1e-3
        assert np.isclose(Xl, expected)
    
    def test_inductor_reactance_invalid_freq(self):
        """Test with invalid frequency."""
        with pytest.raises(ValueError):
            inductor_reactance(freq=-100, L=1e-3)


class TestResonance:
    """Test resonance calculations."""
    
    def test_resonant_frequency(self):
        """Test resonant frequency calculation."""
        L = 1e-3
        C = 1e-6
        f_res = resonant_frequency(L, C)
        expected = 1 / (2 * np.pi * np.sqrt(L * C))
        assert np.isclose(f_res, expected)
    
    def test_resonant_frequency_invalid_l(self):
        """Test with invalid inductance."""
        with pytest.raises(ValueError):
            resonant_frequency(L=0, C=1e-6)
    
    def test_quality_factor(self):
        """Test quality factor calculation."""
        L = 1e-3
        C = 1e-6
        R = 10
        Q = quality_factor(L, C, R)
        expected = (1 / R) * np.sqrt(L / C)
        assert np.isclose(Q, expected)


class TestImpedance:
    """Test impedance calculations."""
    
    def test_impedance_series(self):
        """Test series impedance."""
        z1 = 10 + 5j
        z2 = 20 - 8j
        z_total = impedance_series(z1, z2)
        assert z_total == 30 - 3j
    
    def test_impedance_series_empty(self):
        """Test with no impedances."""
        with pytest.raises(ValueError):
            impedance_series()
    
    def test_impedance_parallel(self):
        """Test parallel impedance."""
        z1 = 100
        z2 = 100
        z_total = impedance_parallel(z1, z2)
        assert np.isclose(z_total, 50)
    
    def test_impedance_parallel_zero(self):
        """Test with zero impedance."""
        with pytest.raises(ValueError):
            impedance_parallel(100, 0)


class TestDividers:
    """Test voltage and current dividers."""
    
    def test_voltage_divider(self):
        """Test voltage divider."""
        Vout = voltage_divider(Vin=12, R1=1000, R2=2000)
        assert Vout == 8
    
    def test_voltage_divider_invalid_r1(self):
        """Test with invalid R1."""
        with pytest.raises(ValueError):
            voltage_divider(Vin=12, R1=0, R2=2000)
    
    def test_current_divider(self):
        """Test current divider."""
        I2 = current_divider(I_in=3, R1=100, R2=200)
        assert I2 == 1


class TestPower:
    """Test power calculations."""
    
    def test_power_dc(self):
        """Test DC power calculation."""
        P = power_dc(V=12, I=2)
        assert P == 24
    
    def test_power_ac(self):
        """Test AC power calculation."""
        P = power_ac(V_rms=120, I_rms=5, power_factor=0.8)
        assert P == 480
    
    def test_power_ac_invalid_pf(self):
        """Test with invalid power factor."""
        with pytest.raises(ValueError):
            power_ac(V_rms=120, I_rms=5, power_factor=1.5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
