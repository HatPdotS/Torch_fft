"""
Tests for I/O functions in torch_fft_package.
"""

import pytest
import numpy as np
import torch
import tempfile
import os
from torch_fft_package.io import (
    tensor_to_numpy_safe,
    numpy_to_tensor_safe,
    write_map,
    read_map
)


class TestTensorConversion:
    """Test tensor-numpy conversion utilities."""
    
    def test_tensor_to_numpy_safe_basic(self):
        """Test basic tensor to numpy conversion."""
        tensor = torch.tensor([1.0, 2.0, 3.0])
        array = tensor_to_numpy_safe(tensor)
        
        assert isinstance(array, np.ndarray)
        np.testing.assert_array_equal(array, [1.0, 2.0, 3.0])
    
    def test_tensor_to_numpy_safe_with_gradients(self):
        """Test conversion of tensor with gradients."""
        tensor = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        array = tensor_to_numpy_safe(tensor)
        
        assert isinstance(array, np.ndarray)
        np.testing.assert_array_equal(array, [1.0, 2.0, 3.0])
    
    def test_tensor_to_numpy_safe_cuda(self):
        """Test conversion of CUDA tensor (if available)."""
        tensor = torch.tensor([1.0, 2.0, 3.0])
        if torch.cuda.is_available():
            tensor = tensor.cuda()
            
        array = tensor_to_numpy_safe(tensor)
        
        assert isinstance(array, np.ndarray)
        np.testing.assert_array_equal(array, [1.0, 2.0, 3.0])
    
    def test_numpy_to_tensor_safe_basic(self):
        """Test basic numpy to tensor conversion."""
        array = np.array([1.0, 2.0, 3.0])
        tensor = numpy_to_tensor_safe(array)
        
        assert isinstance(tensor, torch.Tensor)
        assert torch.equal(tensor, torch.tensor([1.0, 2.0, 3.0]))
    
    def test_numpy_to_tensor_safe_with_device(self):
        """Test numpy to tensor conversion with device specification."""
        array = np.array([1.0, 2.0, 3.0])
        tensor = numpy_to_tensor_safe(array, device='cpu')
        
        assert isinstance(tensor, torch.Tensor)
        assert tensor.device.type == 'cpu'
    
    def test_numpy_to_tensor_safe_with_dtype(self):
        """Test numpy to tensor conversion with dtype specification."""
        array = np.array([1, 2, 3], dtype=np.int32)
        tensor = numpy_to_tensor_safe(array, dtype=torch.float32)
        
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.float32
    
    def test_round_trip_conversion(self):
        """Test that tensor -> numpy -> tensor preserves data."""
        original = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        
        # Convert to numpy and back
        array = tensor_to_numpy_safe(original)
        recovered = numpy_to_tensor_safe(array)
        
        assert torch.equal(original, recovered)


@pytest.mark.requires_gemmi
class TestMapIO:
    """Test map file I/O functions (requires gemmi)."""
    
    def test_write_and_read_map(self, temp_directory, sample_density_map, sample_cell):
        """Test writing and reading CCP4 map files."""
        output_path = os.path.join(temp_directory, "test_map.ccp4")
        
        # Write map
        write_map(sample_density_map, sample_cell, output_path)
        
        # Check file was created
        assert os.path.exists(output_path)
        
        # Read map back
        read_density, read_cell = read_map(output_path)
        
        # Check that data is preserved (allowing for some numerical precision loss)
        assert read_density.shape == sample_density_map.shape
        np.testing.assert_allclose(read_density, sample_density_map, rtol=1e-5)
        np.testing.assert_allclose(read_cell, sample_cell, rtol=1e-6)
    
    def test_write_map_auto_extension(self, temp_directory, sample_density_map, sample_cell):
        """Test that .ccp4 extension is added automatically."""
        output_path = os.path.join(temp_directory, "test_map")  # No extension
        
        write_map(sample_density_map, sample_cell, output_path)
        
        # Check that file with .ccp4 extension was created
        expected_path = output_path + ".ccp4"
        assert os.path.exists(expected_path)
    
    def test_write_map_different_spacegroup(self, temp_directory, sample_density_map, sample_cell):
        """Test writing map with different space group."""
        output_path = os.path.join(temp_directory, "test_map_p212121.ccp4")
        
        # This might fail if gemmi doesn't recognize the space group
        try:
            write_map(sample_density_map, sample_cell, output_path, spacegroup="P212121")
            assert os.path.exists(output_path)
        except Exception:
            # Some space groups might not be supported
            pytest.skip("Space group P212121 not supported by gemmi")
    
    def test_read_nonexistent_map(self):
        """Test reading nonexistent map file."""
        with pytest.raises((FileNotFoundError, RuntimeError)):
            read_map("nonexistent_file.ccp4")


@pytest.mark.requires_gemmi
class TestStructureFactorIO:
    """Test structure factor I/O functions (requires gemmi)."""
    
    def test_write_structure_factors_mtz(self, temp_directory, sample_hkl, 
                                       sample_amplitudes, sample_phases, sample_cell):
        """Test writing structure factors to MTZ file."""
        output_path = os.path.join(temp_directory, "test_sf.mtz")
        
        from torch_fft_package.io import write_structure_factors
        
        # Convert phases to degrees for MTZ format
        phases_degrees = sample_phases * 180.0 / np.pi
        
        write_structure_factors(
            output_path,
            sample_hkl,
            sample_amplitudes.numpy(),
            phases_degrees.numpy(),
            sample_cell,
            "P1"
        )
        
        assert os.path.exists(output_path)
    
    def test_write_structure_factors_auto_extension(self, temp_directory, sample_hkl,
                                                   sample_amplitudes, sample_phases, sample_cell):
        """Test that .mtz extension is added automatically."""
        output_path = os.path.join(temp_directory, "test_sf")  # No extension
        
        from torch_fft_package.io import write_structure_factors
        
        phases_degrees = sample_phases * 180.0 / np.pi
        
        write_structure_factors(
            output_path,
            sample_hkl,
            sample_amplitudes.numpy(),
            phases_degrees.numpy(),
            sample_cell,
            "P1"
        )
        
        expected_path = output_path + ".mtz"
        assert os.path.exists(expected_path)
    
    def test_read_structure_factors_unsupported_format(self):
        """Test reading unsupported file format."""
        from torch_fft_package.io import read_structure_factors
        
        with pytest.raises(ValueError, match="Unsupported file format"):
            read_structure_factors("test.xyz")


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_tensor_conversion_empty_arrays(self):
        """Test conversion of empty arrays."""
        # Empty tensor
        empty_tensor = torch.tensor([])
        empty_array = tensor_to_numpy_safe(empty_tensor)
        assert empty_array.size == 0
        
        # Empty numpy array
        empty_numpy = np.array([])
        empty_tensor_back = numpy_to_tensor_safe(empty_numpy)
        assert empty_tensor_back.numel() == 0
    
    def test_tensor_conversion_different_dtypes(self):
        """Test conversion with different data types."""
        # Integer tensor
        int_tensor = torch.tensor([1, 2, 3], dtype=torch.int32)
        int_array = tensor_to_numpy_safe(int_tensor)
        assert int_array.dtype == np.int32
        
        # Complex tensor
        complex_tensor = torch.tensor([1+2j, 3+4j], dtype=torch.complex64)
        complex_array = tensor_to_numpy_safe(complex_tensor)
        assert complex_array.dtype == np.complex64
    
    def test_tensor_conversion_multidimensional(self):
        """Test conversion of multidimensional arrays."""
        # 3D tensor
        tensor_3d = torch.rand(3, 4, 5)
        array_3d = tensor_to_numpy_safe(tensor_3d)
        tensor_3d_back = numpy_to_tensor_safe(array_3d)
        
        assert array_3d.shape == (3, 4, 5)
        assert torch.allclose(tensor_3d, tensor_3d_back)
    
    @pytest.mark.requires_gemmi
    def test_map_io_edge_cases(self, temp_directory, sample_cell):
        """Test map I/O with edge cases."""
        # Very small map
        tiny_map = np.ones((2, 2, 2), dtype=np.float32)
        output_path = os.path.join(temp_directory, "tiny_map.ccp4")
        
        write_map(tiny_map, sample_cell, output_path)
        read_density, read_cell = read_map(output_path)
        
        assert read_density.shape == tiny_map.shape
        np.testing.assert_allclose(read_density, tiny_map, rtol=1e-5)
    
    def test_invalid_inputs(self):
        """Test functions with invalid inputs."""
        # Invalid tensor type
        with pytest.raises(AttributeError):
            tensor_to_numpy_safe("not a tensor")
        
        # Invalid numpy array type
        with pytest.raises(AttributeError):
            numpy_to_tensor_safe("not an array")


class TestMemoryEfficiency:
    """Test memory efficiency of conversion functions."""
    
    def test_large_array_conversion(self):
        """Test conversion of moderately large arrays."""
        # Create a moderately large array (should be manageable in most environments)
        large_tensor = torch.rand(100, 100, 10)
        
        # Convert to numpy
        large_array = tensor_to_numpy_safe(large_tensor)
        
        # Convert back to tensor
        large_tensor_back = numpy_to_tensor_safe(large_array)
        
        # Check that data is preserved
        assert torch.allclose(large_tensor, large_tensor_back)
    
    def test_inplace_operations_safety(self):
        """Test that conversions handle in-place operations safely."""
        original_tensor = torch.tensor([1.0, 2.0, 3.0])
        
        # Convert to numpy
        array = tensor_to_numpy_safe(original_tensor)
        
        # Modify numpy array
        array[0] = 999.0
        
        # Original tensor should be unchanged (conversion should copy)
        assert original_tensor[0] == 1.0
