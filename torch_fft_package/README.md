# torch_fft_package

A PyTorch-based package for crystallographic FFT operations, providing tools for structure factor transformations, electron density calculations, and difference map analysis.

## Features

- **Structure Factor Transformations**: Convert between intensities and structure factors using French-Wilson algorithms
- **FFT Operations**: Efficient placement of structure factors on reciprocal space grids and FFT to real space
- **Difference Maps**: Advanced difference map calculations with phase refinement capabilities
- **Crystallographic Symmetry**: Handle space group operations and symmetry expansion
- **Batch Processing**: Support for batched operations for high-throughput analysis
- **GPU Acceleration**: Full PyTorch tensor operations with CUDA support

## Installation

### Prerequisites

- Python 3.8 or higher
- PyTorch 1.9.0 or higher
- NumPy 1.20.0 or higher
- gemmi 0.5.0 or higher
- SFC_Torch (for symmetry operations)

### Install from source

```bash
git clone https://github.com/your_username/torch_fft_package.git
cd torch_fft_package
pip install -e .
```

### Install development dependencies

```bash
pip install -e .[dev]
```

## Quick Start

### Basic FFT Operations

```python
import torch
import numpy as np
from torch_fft_package import TorchFFT

# Sample data
hkl = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
cell = [50.0, 60.0, 70.0, 90.0, 90.0, 90.0]  # a, b, c, alpha, beta, gamma
intensities = torch.tensor([100.0, 80.0, 90.0, 60.0])
phases = torch.tensor([0.0, 0.5, 1.0, 1.5])  # in radians
spacegroup = "P1"

# Create FFT object
fft_obj = TorchFFT(
    hkls=hkl,
    cell=cell,
    phases=phases,
    spacegroup=spacegroup,
    I=intensities
)

# Compute electron density map
fft_obj.place_on_grid()
electron_density = fft_obj.fft()

print(f"Electron density shape: {electron_density.shape}")
```

### Difference Map Analysis

```python
from torch_fft_package import TorchDiffMap

# Sample difference map data
I1 = torch.tensor([100.0, 80.0, 90.0, 60.0])  # Dataset 1
I2 = torch.tensor([95.0, 85.0, 88.0, 65.0])   # Dataset 2
sigI1 = torch.tensor([10.0, 8.0, 9.0, 6.0])
sigI2 = torch.tensor([9.5, 8.5, 8.8, 6.5])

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

# Compute difference map
diffmap.place_on_grid()
difference_density = diffmap.fft()

# Refine phases (optional)
diffmap.refine_phases(niter=50)
```

### Working with Structure Factor Files

```python
from torch_fft_package.io import read_structure_factors, write_map

# Read structure factors from MTZ file
sf_data = read_structure_factors('data.mtz', 
                                amplitude_col='F', 
                                phase_col='PHI')

hkl = sf_data['hkl']
amplitudes = torch.tensor(sf_data['amplitudes'])
phases = torch.tensor(sf_data['phases'])
cell = sf_data['cell']
spacegroup = sf_data['spacegroup']

# Create FFT object with amplitudes
fft_obj = TorchFFT(
    hkls=hkl,
    cell=cell,
    phases=phases,
    spacegroup=spacegroup,
    F=amplitudes
)

# Compute and save electron density map
fft_obj.place_on_grid()
density = fft_obj.fft()
fft_obj.write_grid_to_ccp4('output_map.ccp4')
```

## API Reference

### Core Classes

#### TorchFFT

Main class for structure factor transformations and FFT operations.

**Constructor:**
```python
TorchFFT(hkls, cell, phases, spacegroup, I=None, F=None, sigI=None, 
         grid_size=None, max_res=1.7)
```

**Key Methods:**
- `place_on_grid(enforce_hermitian=True)`: Place structure factors on reciprocal space grid
- `fft()`: Compute FFT to obtain electron density
- `write_grid_to_ccp4(pathout)`: Write electron density to CCP4 format
- `get_grid_info()`: Get information about grid setup
- `get_resolution_range()`: Get resolution range of data

#### TorchDiffMap

Extended class for difference map calculations with phase refinement.

**Constructor:**
```python
TorchDiffMap(hkls, cell, phases, spacegroup, I1, sigI1, I2, sigI2, 
             weighting_mode='bayesian', should_I_refine_scales=False, 
             grid_size=None)
```

**Additional Methods:**
- `set_masks(ROI_mask, Protein_mask)`: Set masks for refinement
- `refine_phases(niter, batch_idx=0)`: Refine phases using optimization
- `get_difference_stats()`: Get statistics about difference map

### Utility Functions

#### Processing Functions
- `french_wilson_smooth(I, sigI=None, beta=10.0, eps=1e-12)`: Differentiable French-Wilson transformation
- `binwise_scaling_amplitudes(F1, sigF1, F2, hkls, cell, nbins=100, optimize=False)`: Resolution-dependent scaling
- `gaussian_3d_correlation(tensor, sigma)`: 3D Gaussian smoothing

#### Crystallographic Utilities
- `get_resolution(hkl, cell)`: Calculate resolution for Miller indices
- `calc_rec_space_vector(cell)`: Calculate reciprocal space vectors
- `norm_diff_map(m)`: Normalize difference maps

#### I/O Functions
- `read_structure_factors(file_path, ...)`: Read MTZ/CIF structure factor files
- `write_structure_factors(file_path, ...)`: Write MTZ structure factor files
- `read_map(file_path)`: Read CCP4 map files
- `write_map(density_array, cell_params, output_path)`: Write CCP4 map files

## Advanced Usage

### Batch Processing

```python
# Process multiple datasets simultaneously
batch_size = 3
n_reflections = len(hkl)

batched_I = torch.rand(batch_size, n_reflections) * 100
batched_phases = torch.rand(batch_size, n_reflections) * 2 * np.pi

fft_obj = TorchFFT(
    hkls=hkl,
    cell=cell,
    phases=batched_phases,
    spacegroup=spacegroup,
    I=batched_I
)

fft_obj.place_on_grid()
batch_density = fft_obj.fft()  # Shape: (batch_size, nx, ny, nz)
```

### GPU Acceleration

```python
# Move data to GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
intensities = intensities.to(device)
phases = phases.to(device)

# FFT operations will automatically use GPU
fft_obj = TorchFFT(hkls=hkl, cell=cell, phases=phases, 
                   spacegroup=spacegroup, I=intensities)
```

### Custom Grid Sizes

```python
# Specify custom grid dimensions
custom_grid = (64, 64, 64)
fft_obj = TorchFFT(hkls=hkl, cell=cell, phases=phases, 
                   spacegroup=spacegroup, I=intensities,
                   grid_size=custom_grid)
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

### Development Setup

1. Clone the repository
2. Install development dependencies: `pip install -e .[dev]`
3. Run tests: `pytest`
4. Format code: `black torch_fft_package/`
5. Type checking: `mypy torch_fft_package/`

### Running Tests

```bash
# Run all tests
pytest

# Run specific test module
pytest tests/test_fft.py

# Run with coverage
pytest --cov=torch_fft_package
```

## Dependencies

- **torch**: PyTorch tensor operations and GPU acceleration
- **numpy**: Numerical computations and array operations
- **gemmi**: Crystallographic file I/O (CCP4, MTZ, CIF formats)
- **SFC_Torch**: Crystallographic symmetry operations

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this package in your research, please cite:

```bibtex
@software{torch_fft_package,
  title={torch_fft_package: PyTorch-based crystallographic FFT operations},
  author={Peter},
  year={2024},
  url={https://github.com/your_username/torch_fft_package}
}
```

## Support

For questions, issues, or feature requests, please:

1. Check the documentation
2. Search existing issues on GitHub
3. Create a new issue with detailed information

## Changelog

### Version 0.1.0
- Initial release
- Basic FFT operations for structure factors
- Difference map calculations
- French-Wilson transformations
- Crystallographic I/O support
- Comprehensive test suite
