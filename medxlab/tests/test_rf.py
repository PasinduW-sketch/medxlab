"""
Tests for RF module.
"""

import numpy as np
import pytest

from medxlab.rf import (
    free_space_path_loss, link_budget, received_power, fade_margin,
    free_space_path_loss_sat, slant_range, doppler_shift,
    path_loss_5g, capacity_5g, beamforming_gain
)


class TestLinkBudget:
    """Test link budget functions."""
    
    def test_free_space_path_loss(self):
        """Test FSPL calculation."""
        pl = free_space_path_loss(freq_mhz=2400, distance_km=1)
        # FSPL = 32.44 + 20*log10(2400) + 20*log10(1)
        expected = 32.44 + 20 * np.log10(2400)
        assert np.isclose(pl, expected, rtol=1e-3)
    
    def test_free_space_path_loss_invalid_freq(self):
        """Test with invalid frequency."""
        with pytest.raises(ValueError):
            free_space_path_loss(freq_mhz=0, distance_km=1)
    
    def test_free_space_path_loss_invalid_distance(self):
        """Test with invalid distance."""
        with pytest.raises(ValueError):
            free_space_path_loss(freq_mhz=2400, distance_km=-1)
    
    def test_received_power(self):
        """Test received power calculation."""
        rx_power = received_power(
            tx_power_dbm=20,
            tx_gain_db=15,
            rx_gain_db=15,
            path_loss_db=100
        )
        assert rx_power == -50  # 20 + 15 + 15 - 100
    
    def test_link_budget(self):
        """Test complete link budget."""
        budget = link_budget(
            tx_power_dbm=20,
            tx_gain_db=15,
            rx_gain_db=15,
            path_loss_db=100,
            rx_sensitivity_dbm=-90,
            fade_margin_db=10
        )
        
        assert budget['received_power_dbm'] == -50
        assert budget['link_margin_db'] == 40  # -50 - (-90)
        assert budget['status'] == 'PASS'
    
    def test_fade_margin(self):
        """Test fade margin calculation."""
        fm = fade_margin(distance_km=10, freq_ghz=2.4)
        assert fm > 0
    
    def test_fade_margin_invalid_distance(self):
        """Test with invalid distance."""
        with pytest.raises(ValueError):
            fade_margin(distance_km=0, freq_ghz=2.4)


class TestSatellite:
    """Test satellite functions."""
    
    def test_free_space_path_loss_sat(self):
        """Test satellite FSPL."""
        pl = free_space_path_loss_sat(freq_hz=2.2e9, distance_km=600)
        assert pl > 0
    
    def test_slant_range(self):
        """Test slant range calculation."""
        slant = slant_range(elevation_angle_deg=90, satellite_altitude_km=600)
        assert np.isclose(slant, 600, rtol=1e-3)
    
    def test_slant_range_invalid_elevation(self):
        """Test with invalid elevation."""
        with pytest.raises(ValueError):
            slant_range(elevation_angle_deg=100, satellite_altitude_km=600)
    
    def test_doppler_shift(self):
        """Test Doppler shift calculation."""
        shift = doppler_shift(freq_hz=2.2e9, velocity_ms=7500)
        assert shift > 0
    
    def test_doppler_shift_approaching(self):
        """Test Doppler shift for approaching satellite."""
        shift = doppler_shift(freq_hz=2.2e9, velocity_ms=-7500)
        assert shift < 0


class Test5G:
    """Test 5G functions."""
    
    def test_path_loss_5g(self):
        """Test 5G path loss."""
        pl = path_loss_5g(freq_ghz=3.5, distance_m=500, scenario='uma')
        assert pl > 0
    
    def test_path_loss_5g_invalid_scenario(self):
        """Test with invalid scenario."""
        with pytest.raises(ValueError):
            path_loss_5g(freq_ghz=3.5, distance_m=500, scenario='invalid')
    
    def test_capacity_5g(self):
        """Test 5G capacity calculation."""
        capacity = capacity_5g(bandwidth_hz=100e6, snr_db=20)
        assert capacity > 0
    
    def test_capacity_5g_mimo(self):
        """Test 5G capacity with MIMO."""
        capacity_siso = capacity_5g(bandwidth_hz=100e6, snr_db=20, num_mimo_layers=1)
        capacity_mimo = capacity_5g(bandwidth_hz=100e6, snr_db=20, num_mimo_layers=4)
        assert capacity_mimo == 4 * capacity_siso
    
    def test_capacity_5g_invalid_bandwidth(self):
        """Test with invalid bandwidth."""
        with pytest.raises(ValueError):
            capacity_5g(bandwidth_hz=0, snr_db=20)
    
    def test_beamforming_gain(self):
        """Test beamforming gain."""
        gain = beamforming_gain(num_antennas=64)
        assert gain > 0
    
    def test_beamforming_gain_invalid_antennas(self):
        """Test with invalid antenna count."""
        with pytest.raises(ValueError):
            beamforming_gain(num_antennas=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
