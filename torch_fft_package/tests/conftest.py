"""
Test configuration and fixtures for torch_fft_package tests.
"""

import pytest
import numpy as np
import torch
import tempfile
import os


@pytest.fixture
def sample_hkl():
    """Sample Miller indices for testing."""
    return np.array([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [2, 0, 0],
        [0, 2, 0],
        [0, 0, 2],
        [1, 1, 1],
    ])


@pytest.fixture
def sample_cell():
    """Sample unit cell parameters."""
    return [50.0, 60.0, 70.0, 90.0, 90.0, 90.0]  # a, b, c, alpha, beta, gamma


@pytest.fixture
def sample_intensities():
    """Sample intensity data."""
    return torch.tensor([100.0, 80.0, 90.0, 60.0, 70.0, 65.0, 40.0, 35.0, 30.0, 25.0])


@pytest.fixture
def sample_sigmas():
    """Sample sigma values."""
    return torch.tensor([10.0, 8.0, 9.0, 6.0, 7.0, 6.5, 4.0, 3.5, 3.0, 2.5])


@pytest.fixture
def sample_phases():
    """Sample phase values in radians."""
    return torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5])


@pytest.fixture
def sample_amplitudes():
    """Sample structure factor amplitudes."""
    return torch.tensor([10.0, 8.9, 9.5, 7.7, 8.4, 8.1, 6.3, 5.9, 5.5, 5.0])


@pytest.fixture
def temp_directory():
    """Temporary directory for file I/O tests."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir


@pytest.fixture
def sample_density_map():
    """Sample 3D density map."""
    # Create a simple 3D map with a Gaussian peak
    nx, ny, nz = 20, 20, 20
    x = np.linspace(-2, 2, nx)
    y = np.linspace(-2, 2, ny)
    z = np.linspace(-2, 2, nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    
    # Gaussian peak at center
    density = np.exp(-(X**2 + Y**2 + Z**2))
    return density.astype(np.float32)


@pytest.fixture
def mock_spacegroup():
    """Mock spacegroup for testing."""
    return "P1"


@pytest.fixture
def batch_intensities():
    """Batched intensity data for testing."""
    batch_size = 3
    n_reflections = 10
    return torch.rand(batch_size, n_reflections) * 100


@pytest.fixture
def batch_phases():
    """Batched phase data for testing."""
    batch_size = 3
    n_reflections = 10
    return torch.rand(batch_size, n_reflections) * 2 * np.pi


@pytest.fixture
def device():
    """Get available device for testing."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# Skip tests that require certain dependencies
def pytest_configure(config):
    config.addinivalue_line(
        "markers", "requires_gemmi: mark test as requiring gemmi library"
    )
    config.addinivalue_line(
        "markers", "requires_sfc_torch: mark test as requiring SFC_Torch library"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )


def pytest_collection_modifyitems(config, items):
    """Auto-skip tests based on missing dependencies."""
    
    # Check for gemmi
    try:
        import gemmi
        has_gemmi = True
    except ImportError:
        has_gemmi = False
    
    # Check for SFC_Torch
    try:
        import SFC_Torch
        has_sfc_torch = True
    except ImportError:
        has_sfc_torch = False
    
    skip_gemmi = pytest.mark.skip(reason="gemmi not available")
    skip_sfc_torch = pytest.mark.skip(reason="SFC_Torch not available")
    
    for item in items:
        if "requires_gemmi" in item.keywords and not has_gemmi:
            item.add_marker(skip_gemmi)
        if "requires_sfc_torch" in item.keywords and not has_sfc_torch:
            item.add_marker(skip_sfc_torch)
