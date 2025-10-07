"""
Tests for processing functions in torch_fft_package.
"""

import pytest
import numpy as np
import torch
from torch_fft_package.processing import (
    simple_french_wilson,
    french_wilson_smooth,
    binwise_scaling_amplitudes,
    gaussian_3d_correlation
)


class TestFrenchWilson:
    """Test French-Wilson transformation functions."""
    
    def test_simple_french_wilson(self, sample_intensities):
        """Test simple French-Wilson transformation."""
        amplitudes = simple_french_wilson(sample_intensities)
        
        # Check shape is preserved
        assert amplitudes.shape == sample_intensities.shape
        
        # All amplitudes should be non-negative
        assert torch.all(amplitudes >= 0)
        
        # Check that sqrt relationship holds for positive intensities
        positive_mask = sample_intensities > 0
        expected = torch.sqrt(sample_intensities[positive_mask])
        assert torch.allclose(amplitudes[positive_mask], expected)
    
    def test_simple_french_wilson_negative_values(self):
        """Test simple French-Wilson with negative intensities."""
        intensities = torch.tensor([-1.0, 0.0, 1.0, 4.0])
        amplitudes = simple_french_wilson(intensities)
        
        # Negative values should be clamped to zero
        expected = torch.tensor([0.0, 0.0, 1.0, 2.0])
        assert torch.allclose(amplitudes, expected)
    
    def test_french_wilson_smooth_no_sigma(self, sample_intensities):
        """Test smooth French-Wilson without sigma values."""
        amplitudes = french_wilson_smooth(sample_intensities)
        
        # Check shape is preserved
        assert amplitudes.shape == sample_intensities.shape
        
        # All amplitudes should be positive
        assert torch.all(amplitudes > 0)
        
        # Should be differentiable
        amplitudes_grad = french_wilson_smooth(sample_intensities.requires_grad_(True))
        loss = torch.sum(amplitudes_grad)
        loss.backward()
        assert sample_intensities.grad is not None
    
    def test_french_wilson_smooth_with_sigma(self, sample_intensities, sample_sigmas):
        """Test smooth French-Wilson with sigma values."""
        result = french_wilson_smooth(sample_intensities, sample_sigmas)
        
        # Should return tuple of (amplitudes, sigma_amplitudes)
        assert isinstance(result, tuple)
        assert len(result) == 2
        
        amplitudes, sigma_amplitudes = result
        
        # Check shapes
        assert amplitudes.shape == sample_intensities.shape
        assert sigma_amplitudes.shape == sample_sigmas.shape
        
        # All values should be positive
        assert torch.all(amplitudes > 0)
        assert torch.all(sigma_amplitudes > 0)
    
    def test_french_wilson_smooth_parameters(self, sample_intensities):
        """Test French-Wilson with different parameters."""
        # Test different beta values
        amp1 = french_wilson_smooth(sample_intensities, beta=1.0)
        amp2 = french_wilson_smooth(sample_intensities, beta=100.0)
        
        # Higher beta should be closer to simple clamping
        assert not torch.allclose(amp1, amp2)
        
        # Test different eps values
        amp3 = french_wilson_smooth(sample_intensities, eps=1e-6)
        amp4 = french_wilson_smooth(sample_intensities, eps=1e-3)
        
        assert not torch.allclose(amp3, amp4)
    
    def test_french_wilson_negative_intensities(self):
        """Test French-Wilson with negative intensities."""
        intensities = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
        amplitudes = french_wilson_smooth(intensities, beta=10.0)
        
        # Should handle negative values smoothly
        assert torch.all(amplitudes > 0)
        assert torch.all(torch.isfinite(amplitudes))


class TestBinwiseScaling:
    """Test binwise scaling functions."""
    
    def test_binwise_scaling_basic(self, sample_hkl, sample_cell):
        """Test basic binwise scaling functionality."""
        F1 = torch.rand(10) * 10
        sigF1 = torch.rand(10) * 2
        F2 = torch.rand(10) * 10
        
        F1_scaled, sigF1_scaled = binwise_scaling_amplitudes(
            F1, sigF1, F2, sample_hkl, sample_cell, nbins=3, optimize=False
        )
        
        # Check shapes are preserved
        assert F1_scaled.shape == F1.shape
        assert sigF1_scaled.shape == sigF1.shape
        
        # Check values are finite
        assert torch.all(torch.isfinite(F1_scaled))
        assert torch.all(torch.isfinite(sigF1_scaled))
    
    def test_binwise_scaling_optimization(self, sample_hkl, sample_cell):
        """Test binwise scaling with optimization."""
        F1 = torch.rand(10) * 10
        sigF1 = torch.rand(10) * 2
        F2 = torch.rand(10) * 10
        
        F1_scaled, sigF1_scaled = binwise_scaling_amplitudes(
            F1, sigF1, F2, sample_hkl, sample_cell, nbins=3, optimize=True
        )
        
        # Check shapes are preserved
        assert F1_scaled.shape == F1.shape
        assert sigF1_scaled.shape == sigF1.shape
        
        # Check values are finite
        assert torch.all(torch.isfinite(F1_scaled))
        assert torch.all(torch.isfinite(sigF1_scaled))
    
    def test_binwise_scaling_batched(self, sample_hkl, sample_cell):
        """Test binwise scaling with batched data."""
        batch_size = 2
        n_refl = 10
        F1 = torch.rand(batch_size, n_refl) * 10
        sigF1 = torch.rand(batch_size, n_refl) * 2
        F2 = torch.rand(batch_size, n_refl) * 10
        
        F1_scaled, sigF1_scaled = binwise_scaling_amplitudes(
            F1, sigF1, F2, sample_hkl, sample_cell, nbins=3
        )
        
        # Check shapes are preserved
        assert F1_scaled.shape == (batch_size, n_refl)
        assert sigF1_scaled.shape == (batch_size, n_refl)
    
    def test_binwise_scaling_single_bin(self, sample_hkl, sample_cell):
        """Test binwise scaling with single bin."""
        F1 = torch.rand(10) * 10
        sigF1 = torch.rand(10) * 2
        F2 = torch.rand(10) * 10
        
        F1_scaled, sigF1_scaled = binwise_scaling_amplitudes(
            F1, sigF1, F2, sample_hkl, sample_cell, nbins=1
        )
        
        # Should apply uniform scaling
        scale = torch.mean(F2) / torch.mean(F1)
        expected_F1 = F1 * scale
        
        # Should be approximately equal (allowing for numerical differences)
        assert torch.allclose(F1_scaled, expected_F1, rtol=1e-2)


class TestGaussianCorrelation:
    """Test Gaussian correlation function."""
    
    def test_gaussian_3d_correlation_3d_input(self):
        """Test Gaussian correlation with 3D input."""
        # Create a simple 3D tensor with a spike
        tensor_3d = torch.zeros(10, 10, 10)
        tensor_3d[5, 5, 5] = 1.0
        
        correlated = gaussian_3d_correlation(tensor_3d, sigma=1.0)
        
        # Check shape is preserved
        assert correlated.shape == tensor_3d.shape
        
        # Peak should be smoothed out
        assert correlated[5, 5, 5] < 1.0
        assert torch.sum(correlated > 0.1) > 1  # Should have spread
    
    def test_gaussian_3d_correlation_4d_input(self):
        """Test Gaussian correlation with 4D input (batched)."""
        batch_size = 2
        tensor_4d = torch.zeros(batch_size, 8, 8, 8)
        tensor_4d[0, 4, 4, 4] = 1.0
        tensor_4d[1, 2, 2, 2] = 1.0
        
        correlated = gaussian_3d_correlation(tensor_4d, sigma=1.0)
        
        # Check shape is preserved
        assert correlated.shape == tensor_4d.shape
        
        # Each batch should be processed independently
        assert correlated[0, 4, 4, 4] < 1.0
        assert correlated[1, 2, 2, 2] < 1.0
    
    def test_gaussian_3d_correlation_different_sigmas(self):
        """Test Gaussian correlation with different sigma values."""
        tensor_3d = torch.zeros(12, 12, 12)
        tensor_3d[6, 6, 6] = 1.0
        
        corr_small = gaussian_3d_correlation(tensor_3d, sigma=0.5)
        corr_large = gaussian_3d_correlation(tensor_3d, sigma=2.0)
        
        # Larger sigma should spread the signal more
        small_spread = torch.sum(corr_small > 0.01)
        large_spread = torch.sum(corr_large > 0.01)
        assert large_spread > small_spread
    
    def test_gaussian_3d_correlation_invalid_dimensions(self):
        """Test that invalid dimensions raise appropriate errors."""
        # 2D tensor should raise error
        tensor_2d = torch.zeros(10, 10)
        with pytest.raises(ValueError, match="Expected 3D or 4D tensor"):
            gaussian_3d_correlation(tensor_2d, sigma=1.0)
        
        # 5D tensor should raise error
        tensor_5d = torch.zeros(2, 2, 8, 8, 8)
        with pytest.raises(ValueError, match="Expected 3D or 4D tensor"):
            gaussian_3d_correlation(tensor_5d, sigma=1.0)
    
    def test_gaussian_3d_correlation_numpy_input(self):
        """Test Gaussian correlation with numpy input."""
        # Should handle numpy arrays
        tensor_np = np.zeros((8, 8, 8))
        tensor_np[4, 4, 4] = 1.0
        
        correlated = gaussian_3d_correlation(tensor_np, sigma=1.0)
        
        # Should return torch tensor
        assert isinstance(correlated, torch.Tensor)
        assert correlated.shape == (8, 8, 8)
    
    def test_gaussian_3d_correlation_normalization(self):
        """Test that Gaussian correlation preserves total intensity approximately."""
        tensor_3d = torch.randn(10, 10, 10) * 0.1 + 1.0
        
        correlated = gaussian_3d_correlation(tensor_3d, sigma=1.0)
        
        # Total intensity should be approximately preserved
        original_sum = torch.sum(tensor_3d)
        correlated_sum = torch.sum(correlated)
        
        # Allow for some numerical difference
        assert torch.abs(original_sum - correlated_sum) / original_sum < 0.1


class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_zero_intensities(self):
        """Test functions with zero intensities."""
        zero_intensities = torch.zeros(5)
        
        # Simple French-Wilson
        amp1 = simple_french_wilson(zero_intensities)
        assert torch.all(amp1 == 0)
        
        # Smooth French-Wilson
        amp2 = french_wilson_smooth(zero_intensities)
        assert torch.all(amp2 > 0)  # Should be small positive values due to eps
    
    def test_very_large_values(self):
        """Test functions with very large values."""
        large_intensities = torch.tensor([1e6, 1e8, 1e10])
        
        # Should handle large values without overflow
        amp = french_wilson_smooth(large_intensities)
        assert torch.all(torch.isfinite(amp))
    
    def test_very_small_sigma(self):
        """Test Gaussian correlation with very small sigma."""
        tensor_3d = torch.zeros(8, 8, 8)
        tensor_3d[4, 4, 4] = 1.0
        
        # Very small sigma should barely change the signal
        correlated = gaussian_3d_correlation(tensor_3d, sigma=0.01)
        
        # Should be very close to original
        assert torch.abs(correlated[4, 4, 4] - 1.0) < 0.1
        assert torch.sum(correlated > 0.1) <= 2  # Should be very localized
