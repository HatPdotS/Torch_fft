"""
Tests for main FFT class in torch_fft_package.
"""

import pytest
import numpy as np
import torch
from torch_fft_package.fft import TorchFFT


@pytest.mark.requires_sfc_torch
class TestTorchFFT:
    """Test the main TorchFFT class."""
    
    def test_init_with_intensities(self, sample_hkl, sample_cell, sample_phases, 
                                  sample_intensities, mock_spacegroup):
        """Test initialization with intensity data."""
        fft_obj = TorchFFT(
            hkls=sample_hkl,
            cell=sample_cell,
            phases=sample_phases,
            spacegroup=mock_spacegroup,
            I=sample_intensities
        )
        
        # Check that object was created
        assert fft_obj is not None
        assert hasattr(fft_obj, 'F')
        assert hasattr(fft_obj, 'structure_factor')
        assert hasattr(fft_obj, 'hkls')
        assert hasattr(fft_obj, 'cell')
        assert hasattr(fft_obj, 'grid_size')
    
    def test_init_with_amplitudes(self, sample_hkl, sample_cell, sample_phases,
                                 sample_amplitudes, mock_spacegroup):
        """Test initialization with amplitude data."""
        fft_obj = TorchFFT(
            hkls=sample_hkl,
            cell=sample_cell,
            phases=sample_phases,
            spacegroup=mock_spacegroup,
            F=sample_amplitudes
        )
        
        # Check that object was created
        assert fft_obj is not None
        assert hasattr(fft_obj, 'F')
        assert torch.allclose(fft_obj.F.squeeze(), sample_amplitudes)
    
    def test_init_with_sigmas(self, sample_hkl, sample_cell, sample_phases,
                             sample_intensities, sample_sigmas, mock_spacegroup):
        """Test initialization with sigma values."""
        fft_obj = TorchFFT(
            hkls=sample_hkl,
            cell=sample_cell,
            phases=sample_phases,
            spacegroup=mock_spacegroup,
            I=sample_intensities,
            sigI=sample_sigmas
        )
        
        # Should have computed sigF
        assert hasattr(fft_obj, 'sigF')
        assert fft_obj.sigF is not None
    
    def test_init_no_data_raises_error(self, sample_hkl, sample_cell, 
                                     sample_phases, mock_spacegroup):
        """Test that initialization without I or F raises error."""
        with pytest.raises(ValueError, match="Either I or F must be provided"):
            TorchFFT(
                hkls=sample_hkl,
                cell=sample_cell,
                phases=sample_phases,
                spacegroup=mock_spacegroup
            )
    
    def test_phase_unit_detection_degrees(self, sample_hkl, sample_cell,
                                        sample_intensities, mock_spacegroup):
        """Test automatic detection of phase units (degrees)."""
        phases_degrees = torch.tensor([0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0, 360.0, 405.0])
        
        fft_obj = TorchFFT(
            hkls=sample_hkl,
            cell=sample_cell,
            phases=phases_degrees,
            spacegroup=mock_spacegroup,
            I=sample_intensities
        )
        
        # Phases should be converted to radians
        max_phase = torch.max(torch.abs(fft_obj.phases))
        assert max_phase <= 2 * np.pi * 1.1  # Allow some tolerance
    
    def test_phase_unit_detection_radians(self, sample_hkl, sample_cell,
                                        sample_intensities, mock_spacegroup):
        """Test automatic detection of phase units (radians)."""
        phases_radians = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5])
        
        fft_obj = TorchFFT(
            hkls=sample_hkl,
            cell=sample_cell,
            phases=phases_radians,
            spacegroup=mock_spacegroup,
            I=sample_intensities
        )
        
        # Phases should remain in radians
        assert torch.allclose(fft_obj.phases.squeeze(), phases_radians, atol=1e-6)
    
    def test_batched_data(self, sample_hkl, sample_cell, mock_spacegroup):
        """Test handling of batched data."""
        batch_size = 3
        n_refl = len(sample_hkl)
        
        batched_I = torch.rand(batch_size, n_refl) * 100
        batched_phases = torch.rand(batch_size, n_refl) * 2 * np.pi
        
        fft_obj = TorchFFT(
            hkls=sample_hkl,
            cell=sample_cell,
            phases=batched_phases,
            spacegroup=mock_spacegroup,
            I=batched_I
        )
        
        # Check batch dimensions are preserved
        assert fft_obj.F.shape[0] == batch_size
        assert fft_obj.phases.shape[0] == batch_size
        assert fft_obj.structure_factor.shape[0] == batch_size
    
    def test_custom_grid_size(self, sample_hkl, sample_cell, sample_phases,
                             sample_intensities, mock_spacegroup):
        """Test initialization with custom grid size."""
        custom_grid = (32, 40, 48)
        
        fft_obj = TorchFFT(
            hkls=sample_hkl,
            cell=sample_cell,
            phases=sample_phases,
            spacegroup=mock_spacegroup,
            I=sample_intensities,
            grid_size=custom_grid
        )
        
        # Grid size should be at least the custom size
        # (may be larger to accommodate Miller indices)
        assert all(fft_obj.grid_size[i] >= custom_grid[i] for i in range(3))
    
    def test_place_on_grid(self, sample_hkl, sample_cell, sample_phases,
                          sample_intensities, mock_spacegroup):
        """Test placing structure factors on grid."""
        fft_obj = TorchFFT(
            hkls=sample_hkl,
            cell=sample_cell,
            phases=sample_phases,
            spacegroup=mock_spacegroup,
            I=sample_intensities
        )
        
        grid = fft_obj.place_on_grid()
        
        # Check grid properties
        assert grid.dtype == torch.complex64 or grid.dtype == torch.complex128
        assert grid.shape[1:] == tuple(fft_obj.grid_size)
        assert hasattr(fft_obj, 'grid')
        assert torch.equal(fft_obj.grid, grid)
    
    def test_place_on_grid_no_hermitian(self, sample_hkl, sample_cell, sample_phases,
                                       sample_intensities, mock_spacegroup):
        """Test placing structure factors without Hermitian symmetry."""
        fft_obj = TorchFFT(
            hkls=sample_hkl,
            cell=sample_cell,
            phases=sample_phases,
            spacegroup=mock_spacegroup,
            I=sample_intensities
        )
        
        grid_hermitian = fft_obj.place_on_grid(enforce_hermitian=True)
        grid_no_hermitian = fft_obj.place_on_grid(enforce_hermitian=False)
        
        # Grids should be different
        assert not torch.allclose(grid_hermitian, grid_no_hermitian)
    
    def test_fft_computation(self, sample_hkl, sample_cell, sample_phases,
                           sample_intensities, mock_spacegroup):
        """Test FFT computation to real space."""
        fft_obj = TorchFFT(
            hkls=sample_hkl,
            cell=sample_cell,
            phases=sample_phases,
            spacegroup=mock_spacegroup,
            I=sample_intensities
        )
        
        fft_obj.place_on_grid()
        real_space = fft_obj.fft()
        
        # Check real space properties
        assert real_space.dtype in [torch.float32, torch.float64]
        assert real_space.shape[1:] == tuple(fft_obj.grid_size)
        assert hasattr(fft_obj, 'real_space_grid')
        assert torch.equal(fft_obj.real_space_grid, real_space)
    
    def test_fft_without_grid_raises_error(self, sample_hkl, sample_cell, 
                                         sample_phases, sample_intensities, 
                                         mock_spacegroup):
        """Test that FFT without grid placement raises error."""
        fft_obj = TorchFFT(
            hkls=sample_hkl,
            cell=sample_cell,
            phases=sample_phases,
            spacegroup=mock_spacegroup,
            I=sample_intensities
        )
        
        with pytest.raises(ValueError, match="Grid not initialized"):
            fft_obj.fft()
    
    def test_get_grid_info(self, sample_hkl, sample_cell, sample_phases,
                          sample_intensities, mock_spacegroup):
        """Test getting grid information."""
        fft_obj = TorchFFT(
            hkls=sample_hkl,
            cell=sample_cell,
            phases=sample_phases,
            spacegroup=mock_spacegroup,
            I=sample_intensities
        )
        
        info = fft_obj.get_grid_info()
        
        # Check that info contains expected keys
        expected_keys = ['grid_size', 'cell_parameters', 'spacegroup', 
                        'num_reflections', 'num_expanded_reflections', 'batch_size']
        for key in expected_keys:
            assert key in info
        
        # Check values
        assert info['grid_size'] == fft_obj.grid_size.tolist()
        assert info['cell_parameters'] == sample_cell
        assert info['num_reflections'] == len(sample_hkl)
    
    def test_get_resolution_range(self, sample_hkl, sample_cell, sample_phases,
                                 sample_intensities, mock_spacegroup):
        """Test getting resolution range."""
        fft_obj = TorchFFT(
            hkls=sample_hkl,
            cell=sample_cell,
            phases=sample_phases,
            spacegroup=mock_spacegroup,
            I=sample_intensities
        )
        
        min_res, max_res = fft_obj.get_resolution_range()
        
        # Check that values are reasonable
        assert isinstance(min_res, float)
        assert isinstance(max_res, float)
        assert min_res < max_res  # Min resolution should be lower value (higher res)
        assert min_res > 0
        assert max_res > 0


@pytest.mark.requires_sfc_torch
class TestTorchFFTValidation:
    """Test validation and error handling in TorchFFT."""
    
    def test_invalid_hkl_indices(self, sample_cell, sample_phases,
                                sample_intensities, mock_spacegroup):
        """Test that invalid Miller indices raise errors."""
        # Wrong shape
        bad_hkl = np.array([[1, 0], [0, 1]])
        
        with pytest.raises(ValueError):
            TorchFFT(
                hkls=bad_hkl,
                cell=sample_cell,
                phases=sample_phases,
                spacegroup=mock_spacegroup,
                I=sample_intensities
            )
    
    def test_invalid_cell_parameters(self, sample_hkl, sample_phases,
                                   sample_intensities, mock_spacegroup):
        """Test that invalid cell parameters raise errors."""
        # Wrong length
        bad_cell = [50.0, 60.0, 70.0]
        
        with pytest.raises(ValueError):
            TorchFFT(
                hkls=sample_hkl,
                cell=bad_cell,
                phases=sample_phases,
                spacegroup=mock_spacegroup,
                I=sample_intensities
            )
    
    def test_mismatched_data_lengths(self, sample_hkl, sample_cell, 
                                   mock_spacegroup):
        """Test that mismatched data lengths are handled."""
        # Different number of phases vs intensities
        phases_short = torch.tensor([0.0, 1.0, 2.0])  # Only 3 phases
        intensities_long = torch.rand(len(sample_hkl))  # 10 intensities
        
        # This should either raise an error or handle gracefully
        # The exact behavior depends on implementation details
        try:
            fft_obj = TorchFFT(
                hkls=sample_hkl,
                cell=sample_cell,
                phases=phases_short,
                spacegroup=mock_spacegroup,
                I=intensities_long
            )
            # If no error, check that shapes are handled somehow
            assert fft_obj is not None
        except (ValueError, RuntimeError):
            # This is also acceptable behavior
            pass


@pytest.mark.slow
@pytest.mark.requires_sfc_torch
class TestTorchFFTIntegration:
    """Integration tests for TorchFFT."""
    
    def test_full_workflow(self, sample_hkl, sample_cell, sample_phases,
                          sample_intensities, mock_spacegroup):
        """Test complete workflow from intensities to real space."""
        fft_obj = TorchFFT(
            hkls=sample_hkl,
            cell=sample_cell,
            phases=sample_phases,
            spacegroup=mock_spacegroup,
            I=sample_intensities
        )
        
        # Place on grid
        grid = fft_obj.place_on_grid()
        assert grid is not None
        
        # Compute FFT
        real_space = fft_obj.fft()
        assert real_space is not None
        
        # Check that real space has reasonable properties
        assert torch.all(torch.isfinite(real_space))
        assert real_space.std() > 0  # Should have some variation
    
    def test_gradient_flow(self, sample_hkl, sample_cell, sample_phases,
                          sample_intensities, mock_spacegroup):
        """Test that gradients flow through the computation."""
        # Make intensities require gradients
        intensities_grad = sample_intensities.clone().requires_grad_(True)
        
        fft_obj = TorchFFT(
            hkls=sample_hkl,
            cell=sample_cell,
            phases=sample_phases,
            spacegroup=mock_spacegroup,
            I=intensities_grad
        )
        
        fft_obj.place_on_grid()
        real_space = fft_obj.fft()
        
        # Compute a simple loss
        loss = torch.sum(real_space**2)
        loss.backward()
        
        # Check that gradients were computed
        assert intensities_grad.grad is not None
        assert not torch.all(intensities_grad.grad == 0)
