#!/usr/bin/env python3
"""
Basic usage example for torch_fft_package.

This script demonstrates how to use the main classes and functions
of the torch_fft_package for crystallographic FFT operations.
"""

import torch
import numpy as np

# Import the main classes from the package
from torch_fft_package import TorchFFT, TorchDiffMap
from torch_fft_package.utils import get_resolution, calc_rec_space_vector
from torch_fft_package.processing import french_wilson_smooth


def basic_fft_example():
    """Demonstrate basic FFT operations."""
    print("=== Basic FFT Example ===")
    
    # Create sample crystallographic data
    hkl = np.array([
        [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [1, 1, 0], [1, 0, 1], [0, 1, 1],
        [2, 0, 0], [0, 2, 0], [0, 0, 2],
        [1, 1, 1]
    ])
    
    # Unit cell parameters: a, b, c, alpha, beta, gamma
    cell = [50.0, 60.0, 70.0, 90.0, 90.0, 90.0]
    
    # Sample intensities and phases
    intensities = torch.tensor([100.0, 80.0, 90.0, 60.0, 70.0, 65.0, 40.0, 35.0, 30.0, 25.0])
    phases = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5])  # radians
    
    spacegroup = "P1"
    
    print(f"Number of reflections: {len(hkl)}")
    print(f"Unit cell: {cell}")
    print(f"Space group: {spacegroup}")
    
    # Calculate resolutions
    resolutions = get_resolution(hkl, cell)
    print(f"Resolution range: {np.min(resolutions):.2f} - {np.max(resolutions):.2f} Å")
    
    try:
        # Create TorchFFT object
        fft_obj = TorchFFT(
            hkls=hkl,
            cell=cell,
            phases=phases,
            spacegroup=spacegroup,
            I=intensities
        )
        
        print("TorchFFT object created successfully!")
        
        # Get grid information
        grid_info = fft_obj.get_grid_info()
        print(f"Grid size: {grid_info['grid_size']}")
        print(f"Batch size: {grid_info['batch_size']}")
        
        # Place structure factors on grid
        grid = fft_obj.place_on_grid()
        print(f"Reciprocal space grid shape: {grid.shape}")
        
        # Compute FFT to real space
        electron_density = fft_obj.fft()
        print(f"Electron density shape: {electron_density.shape}")
        print(f"Electron density stats: mean={torch.mean(electron_density):.4f}, "
              f"std={torch.std(electron_density):.4f}")
        
        # Write to CCP4 format (will fail without proper I/O setup, but shows the API)
        try:
            fft_obj.write_grid_to_ccp4("example_map.ccp4")
            print("Map written to example_map.ccp4")
        except Exception as e:
            print(f"Note: Map writing failed (expected without gemmi): {e}")
    
    except Exception as e:
        print(f"Error in FFT operations (likely missing SFC_Torch): {e}")


def french_wilson_example():
    """Demonstrate French-Wilson transformation."""
    print("\n=== French-Wilson Example ===")
    
    # Sample intensity data with some negative values
    intensities = torch.tensor([-5.0, 0.0, 10.0, 25.0, 50.0, 100.0])
    sigmas = torch.tensor([5.0, 3.0, 3.2, 5.0, 7.1, 10.0])
    
    print(f"Original intensities: {intensities}")
    print(f"Intensity sigmas: {sigmas}")
    
    # Apply French-Wilson transformation
    amplitudes, amp_sigmas = french_wilson_smooth(intensities, sigmas)
    
    print(f"Structure factor amplitudes: {amplitudes}")
    print(f"Amplitude sigmas: {amp_sigmas}")
    
    # Show that the transformation is differentiable
    intensities_grad = intensities.clone().requires_grad_(True)
    amplitudes_grad = french_wilson_smooth(intensities_grad)
    
    loss = torch.sum(amplitudes_grad**2)
    loss.backward()
    
    print(f"Gradients computed: {intensities_grad.grad is not None}")
    print(f"Sample gradient: {intensities_grad.grad[2]:.4f}")


def batch_processing_example():
    """Demonstrate batch processing capabilities."""
    print("\n=== Batch Processing Example ===")
    
    # Sample data
    hkl = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
    cell = [30.0, 30.0, 30.0, 90.0, 90.0, 90.0]
    spacegroup = "P1"
    
    # Create batched data
    batch_size = 3
    n_reflections = len(hkl)
    
    batched_intensities = torch.rand(batch_size, n_reflections) * 100
    batched_phases = torch.rand(batch_size, n_reflections) * 2 * np.pi
    
    print(f"Batch size: {batch_size}")
    print(f"Intensities shape: {batched_intensities.shape}")
    print(f"Phases shape: {batched_phases.shape}")
    
    try:
        # Create FFT object with batched data
        fft_obj = TorchFFT(
            hkls=hkl,
            cell=cell,
            phases=batched_phases,
            spacegroup=spacegroup,
            I=batched_intensities
        )
        
        print("Batch FFT object created successfully!")
        
        # Process all batches simultaneously
        fft_obj.place_on_grid()
        batch_density = fft_obj.fft()
        
        print(f"Batch electron density shape: {batch_density.shape}")
        
        # Show statistics for each batch
        for i in range(batch_size):
            mean_density = torch.mean(batch_density[i])
            std_density = torch.std(batch_density[i])
            print(f"Batch {i}: mean={mean_density:.4f}, std={std_density:.4f}")
    
    except Exception as e:
        print(f"Error in batch processing (likely missing SFC_Torch): {e}")


def difference_map_example():
    """Demonstrate difference map calculations."""
    print("\n=== Difference Map Example ===")
    
    # Sample data for two datasets
    hkl = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
    cell = [40.0, 40.0, 40.0, 90.0, 90.0, 90.0]
    phases = torch.tensor([0.0, 0.5, 1.0, 1.5])
    spacegroup = "P1"
    
    # Two datasets with slight differences
    I1 = torch.tensor([100.0, 80.0, 90.0, 60.0])
    I2 = torch.tensor([95.0, 85.0, 88.0, 65.0])
    sigI1 = torch.tensor([10.0, 8.0, 9.0, 6.0])
    sigI2 = torch.tensor([9.5, 8.5, 8.8, 6.5])
    
    print(f"Dataset 1 intensities: {I1}")
    print(f"Dataset 2 intensities: {I2}")
    print(f"Intensity differences: {I1 - I2}")
    
    try:
        # Create difference map object
        diffmap = TorchDiffMap(
            hkls=hkl,
            cell=cell,
            phases=phases,
            spacegroup=spacegroup,
            I1=I1,
            sigI1=sigI1,
            I2=I2,
            sigI2=sigI2,
            weighting_mode='bayesian'
        )
        
        print("TorchDiffMap object created successfully!")
        
        # Get difference statistics
        stats = diffmap.get_difference_stats()
        print(f"Difference statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value:.4f}")
        
        # Compute difference map
        diffmap.place_on_grid()
        difference_density = diffmap.fft()
        
        print(f"Difference density shape: {difference_density.shape}")
        print(f"Difference density stats: mean={torch.mean(difference_density):.4f}, "
              f"std={torch.std(difference_density):.4f}")
    
    except Exception as e:
        print(f"Error in difference map calculation (likely missing SFC_Torch): {e}")


def utility_functions_example():
    """Demonstrate utility functions."""
    print("\n=== Utility Functions Example ===")
    
    # Cell parameters
    cell = [50.0, 60.0, 70.0, 90.0, 100.0, 110.0]  # Non-orthogonal cell
    
    print(f"Unit cell: {cell}")
    
    # Calculate reciprocal space vectors
    rec_vectors = calc_rec_space_vector(cell)
    print(f"Reciprocal space vectors shape: {rec_vectors.shape}")
    print(f"a* vector: {rec_vectors[:, 0]}")
    
    # Sample Miller indices
    hkl = np.array([[1, 0, 0], [2, 0, 0], [1, 1, 0], [1, 1, 1]])
    
    # Calculate resolutions
    resolutions = get_resolution(hkl, cell)
    print(f"Miller indices: {hkl.tolist()}")
    print(f"Resolutions: {resolutions}")
    
    # Show resolution ordering
    sorted_indices = np.argsort(resolutions)
    print("Reflections ordered by resolution (high to low):")
    for i in sorted_indices:
        print(f"  {hkl[i]} -> {resolutions[i]:.2f} Å")


def main():
    """Run all examples."""
    print("torch_fft_package Examples")
    print("=" * 50)
    
    # Check if required dependencies are available
    try:
        import torch
        import numpy as np
        print(f"PyTorch version: {torch.__version__}")
        print(f"NumPy version: {np.__version__}")
    except ImportError as e:
        print(f"Missing required dependency: {e}")
        return
    
    # Check optional dependencies
    try:
        import gemmi
        print(f"gemmi version: {gemmi.__version__}")
    except ImportError:
        print("Note: gemmi not available - I/O functions will be limited")
    
    try:
        import SFC_Torch
        print("SFC_Torch available")
    except ImportError:
        print("Note: SFC_Torch not available - symmetry operations will fail")
    
    print()
    
    # Run examples
    basic_fft_example()
    french_wilson_example()
    batch_processing_example()
    difference_map_example()
    utility_functions_example()
    
    print("\n" + "=" * 50)
    print("Examples completed!")
    print("Note: Some examples may show errors due to missing optional dependencies.")
    print("This is expected and shows the package's graceful error handling.")


if __name__ == "__main__":
    main()
