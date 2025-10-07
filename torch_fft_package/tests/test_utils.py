"""
Tests for utility functions in torch_fft_package.
"""

import pytest
import numpy as np
import torch
from torch_fft_package.utils import (
    get_resolution,
    calc_rec_space_vector,
    norm_diff_map,
    ensure_tensor_batched,
    validate_hkl_indices,
    validate_cell_parameters
)


class TestResolutionCalculation:
    """Test resolution calculation functions."""
    
    def test_calc_rec_space_vector(self, sample_cell):
        """Test reciprocal space vector calculation."""
        rec_vectors = calc_rec_space_vector(sample_cell)
        
        # Check shape
        assert rec_vectors.shape == (3, 3)
        
        # Check that it's not all zeros
        assert not np.allclose(rec_vectors, 0)
        
        # For orthorhombic cell, off-diagonal elements should be small
        if all(angle == 90.0 for angle in sample_cell[3:]):
            off_diag = rec_vectors - np.diag(np.diag(rec_vectors))
            assert np.allclose(off_diag, 0, atol=1e-10)
    
    def test_get_resolution(self, sample_hkl, sample_cell):
        """Test resolution calculation."""
        resolutions = get_resolution(sample_hkl, sample_cell)
        
        # Check shape
        assert resolutions.shape == (len(sample_hkl),)
        
        # All resolutions should be positive
        assert np.all(resolutions > 0)
        
        # Lower order reflections should have higher resolution
        # (1,0,0) should have higher resolution than (2,0,0)
        h100_idx = np.where((sample_hkl == [1, 0, 0]).all(axis=1))[0][0]
        h200_idx = np.where((sample_hkl == [2, 0, 0]).all(axis=1))[0][0]
        assert resolutions[h100_idx] > resolutions[h200_idx]


class TestTensorOperations:
    """Test tensor utility functions."""
    
    def test_norm_diff_map_3d(self):
        """Test normalization of 3D tensor."""
        # Create test tensor with known mean and std
        tensor_3d = torch.randn(10, 10, 10) * 2 + 5
        
        normalized = norm_diff_map(tensor_3d)
        
        # Check that mean is close to 0 and std is close to 1
        assert torch.abs(torch.mean(normalized)) < 1e-5
        assert torch.abs(torch.std(normalized) - 1) < 1e-5
    
    def test_norm_diff_map_4d(self):
        """Test normalization of 4D tensor with batch dimension."""
        batch_size = 3
        tensor_4d = torch.randn(batch_size, 10, 10, 10) * 2 + 5
        
        normalized = norm_diff_map(tensor_4d)
        
        # Check that each batch has mean close to 0 and std close to 1
        for b in range(batch_size):
            batch_mean = torch.mean(normalized[b])
            batch_std = torch.std(normalized[b])
            assert torch.abs(batch_mean) < 1e-5
            assert torch.abs(batch_std - 1) < 1e-5
    
    def test_norm_diff_map_invalid_dim(self):
        """Test that invalid dimensions raise error."""
        tensor_2d = torch.randn(10, 10)
        
        with pytest.raises(ValueError, match="Expected 3D or 4D tensor"):
            norm_diff_map(tensor_2d)
    
    def test_ensure_tensor_batched(self):
        """Test adding batch dimension to tensors."""
        # 1D tensor should get batch dimension
        tensor_1d = torch.randn(10)
        batched = ensure_tensor_batched(tensor_1d)
        assert batched.shape == (1, 10)
        
        # 2D tensor should remain unchanged
        tensor_2d = torch.randn(3, 10)
        batched = ensure_tensor_batched(tensor_2d)
        assert batched.shape == (3, 10)
        assert torch.equal(tensor_2d, batched)


class TestValidation:
    """Test validation functions."""
    
    def test_validate_hkl_indices_valid(self, sample_hkl):
        """Test validation with valid Miller indices."""
        # Should not raise any exception
        validate_hkl_indices(sample_hkl)
    
    def test_validate_hkl_indices_invalid_type(self):
        """Test validation with invalid type."""
        with pytest.raises(ValueError, match="Miller indices must be a numpy array"):
            validate_hkl_indices([[1, 0, 0], [0, 1, 0]])
    
    def test_validate_hkl_indices_invalid_shape(self):
        """Test validation with invalid shape."""
        # Wrong number of columns
        with pytest.raises(ValueError, match="Miller indices must be \\(N, 3\\) array"):
            validate_hkl_indices(np.array([[1, 0], [0, 1]]))
        
        # 1D array
        with pytest.raises(ValueError, match="Miller indices must be \\(N, 3\\) array"):
            validate_hkl_indices(np.array([1, 0, 0]))
    
    def test_validate_hkl_indices_invalid_dtype(self):
        """Test validation with invalid data type."""
        with pytest.raises(ValueError, match="Miller indices must be integers"):
            validate_hkl_indices(np.array([[1.5, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    
    def test_validate_cell_parameters_valid(self, sample_cell):
        """Test validation with valid cell parameters."""
        # Should not raise any exception
        validate_cell_parameters(sample_cell)
    
    def test_validate_cell_parameters_invalid_length(self):
        """Test validation with wrong number of parameters."""
        with pytest.raises(ValueError, match="Cell parameters must have 6 values"):
            validate_cell_parameters([50.0, 60.0, 70.0])
    
    def test_validate_cell_parameters_negative_lengths(self):
        """Test validation with negative cell dimensions."""
        with pytest.raises(ValueError, match="Unit cell dimensions must be positive"):
            validate_cell_parameters([-50.0, 60.0, 70.0, 90.0, 90.0, 90.0])
    
    def test_validate_cell_parameters_invalid_angles(self):
        """Test validation with invalid angles."""
        # Zero angle
        with pytest.raises(ValueError, match="Unit cell angles must be between 0 and 180"):
            validate_cell_parameters([50.0, 60.0, 70.0, 0.0, 90.0, 90.0])
        
        # Angle >= 180
        with pytest.raises(ValueError, match="Unit cell angles must be between 0 and 180"):
            validate_cell_parameters([50.0, 60.0, 70.0, 180.0, 90.0, 90.0])


@pytest.mark.requires_gemmi
class TestMaskLoading:
    """Test mask loading functionality (requires gemmi)."""
    
    def test_load_mask_as_tensor(self, temp_directory):
        """Test loading mask from CCP4 file."""
        # This test would require creating a mock CCP4 file
        # or having sample data available
        pytest.skip("Requires sample CCP4 mask file for testing")


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_resolution_calculation_edge_cases(self):
        """Test resolution calculation with edge cases."""
        # Single reflection
        single_hkl = np.array([[1, 0, 0]])
        cell = [10.0, 10.0, 10.0, 90.0, 90.0, 90.0]
        res = get_resolution(single_hkl, cell)
        assert len(res) == 1
        assert res[0] == 10.0  # 1/1 * 10 = 10
        
        # Origin reflection (should be handled gracefully)
        origin_hkl = np.array([[0, 0, 0]])
        res = get_resolution(origin_hkl, cell)
        assert len(res) == 1
        assert np.isinf(res[0])  # Resolution at origin is infinite
    
    def test_empty_arrays(self):
        """Test functions with empty arrays."""
        empty_hkl = np.empty((0, 3), dtype=int)
        cell = [10.0, 10.0, 10.0, 90.0, 90.0, 90.0]
        
        res = get_resolution(empty_hkl, cell)
        assert len(res) == 0
        
        validate_hkl_indices(empty_hkl)  # Should not raise
