"""
torch_fft_package: A PyTorch-based package for crystallographic FFT operations.

This package provides tools for:
- Converting between intensities and structure factors
- Placing structure factors on reciprocal space grids
- Computing electron density maps via FFT
- Calculating difference maps with phase refinement
- Handling crystallographic symmetry operations

Main Classes:
    TorchFFT: Core class for structure factor transformations
    TorchDiffMap: Extended class for difference map calculations

Modules:
    utils: Utility functions for crystallographic calculations
    processing: Data processing and transformation functions
    io: Input/output functions for crystallographic file formats
    fft: Main FFT class implementation
    diffmap: Difference map class implementation
"""

__version__ = "0.1.0"
__author__ = "Peter"
__email__ = ""
__description__ = "PyTorch-based crystallographic FFT operations"

# Import main classes
from .fft import TorchFFT
from .diffmap import TorchDiffMap

# Import key utility functions
from .utils import (
    get_resolution,
    calc_rec_space_vector,
    load_mask_as_tensor,
    norm_diff_map,
    validate_hkl_indices,
    validate_cell_parameters
)

# Import processing functions
from .processing import (
    french_wilson_smooth,
    simple_french_wilson,
    binwise_scaling_amplitudes,
    gaussian_3d_correlation
)

# Import I/O functions
from .io import (
    write_map,
    read_map,
    read_structure_factors,
    write_structure_factors,
    tensor_to_numpy_safe,
    numpy_to_tensor_safe
)

# Define what gets imported with "from torch_fft_package import *"
__all__ = [
    # Main classes
    'TorchFFT',
    'TorchDiffMap',
    
    # Utility functions
    'get_resolution',
    'calc_rec_space_vector',
    'load_mask_as_tensor',
    'norm_diff_map',
    'validate_hkl_indices',
    'validate_cell_parameters',
    
    # Processing functions
    'french_wilson_smooth',
    'simple_french_wilson',
    'binwise_scaling_amplitudes',
    'gaussian_3d_correlation',
    
    # I/O functions
    'write_map',
    'read_map',
    'read_structure_factors',
    'write_structure_factors',
    'tensor_to_numpy_safe',
    'numpy_to_tensor_safe',
]

# Package metadata
__package_info__ = {
    'name': 'torch_fft_package',
    'version': __version__,
    'description': __description__,
    'author': __author__,
    'email': __email__,
    'url': 'https://github.com/your_username/torch_fft_package',
    'license': 'MIT',
    'keywords': ['crystallography', 'pytorch', 'fft', 'structure-factors', 'electron-density'],
    'classifiers': [
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Chemistry',
        'Topic :: Scientific/Engineering :: Physics',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
    ],
}


def get_version():
    """Return the package version."""
    return __version__


def get_package_info():
    """Return package metadata."""
    return __package_info__.copy()


def check_dependencies():
    """
    Check if all required dependencies are available.
    
    Returns:
        dict: Status of each dependency
    """
    deps = {}
    
    try:
        import torch
        deps['torch'] = torch.__version__
    except ImportError:
        deps['torch'] = 'NOT FOUND'
    
    try:
        import numpy
        deps['numpy'] = numpy.__version__
    except ImportError:
        deps['numpy'] = 'NOT FOUND'
    
    try:
        import gemmi
        deps['gemmi'] = gemmi.__version__
    except ImportError:
        deps['gemmi'] = 'NOT FOUND'
    
    try:
        import SFC_Torch
        deps['SFC_Torch'] = 'FOUND'
    except ImportError:
        deps['SFC_Torch'] = 'NOT FOUND'
    
    return deps


def print_dependency_status():
    """Print the status of all dependencies."""
    deps = check_dependencies()
    print("Dependency Status:")
    print("-" * 30)
    for name, status in deps.items():
        status_symbol = "✓" if status != 'NOT FOUND' else "✗"
        print(f"{status_symbol} {name}: {status}")


# Compatibility aliases for backward compatibility
torch_fft = TorchFFT  # Original class name
torch_diffmap = TorchDiffMap  # Original class name

# Add compatibility warning
import warnings

def _deprecation_warning(old_name, new_name):
    """Helper to issue deprecation warnings."""
    warnings.warn(
        f"'{old_name}' is deprecated and will be removed in a future version. "
        f"Use '{new_name}' instead.",
        DeprecationWarning,
        stacklevel=3
    )

# Override the compatibility aliases to issue warnings
class _DeprecatedTorchFFT(TorchFFT):
    def __init__(self, *args, **kwargs):
        _deprecation_warning('torch_fft', 'TorchFFT')
        super().__init__(*args, **kwargs)

class _DeprecatedTorchDiffMap(TorchDiffMap):
    def __init__(self, *args, **kwargs):
        _deprecation_warning('torch_diffmap', 'TorchDiffMap')
        super().__init__(*args, **kwargs)

# Replace aliases with deprecated versions
torch_fft = _DeprecatedTorchFFT
torch_diffmap = _DeprecatedTorchDiffMap
