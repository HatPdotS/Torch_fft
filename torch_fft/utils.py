"""
Utility functions for torch_fft package.

This module contains helper functions for crystallographic calculations,
resolution calculations, and tensor operations.
"""

import torch
import numpy as np
import gemmi


def get_resolution(hkl: np.ndarray, cell: list) -> np.ndarray:
    """
    Calculate resolution for given Miller indices and unit cell parameters.
    
    Args:
        hkl: Miller indices as numpy array of shape (N, 3)
        cell: Unit cell parameters [a, b, c, alpha, beta, gamma]
        
    Returns:
        Array of resolution values in Angstroms
    """
    rec = calc_rec_space_vector(cell)
    return 1 / np.sqrt(np.sum((hkl @ rec)**2, axis=1))


def calc_rec_space_vector(cell: list) -> np.ndarray:
    """
    Calculate reciprocal space basis vectors from unit cell parameters.
    
    Args:
        cell: Unit cell parameters [a, b, c, alpha, beta, gamma]
              where angles are in degrees
              
    Returns:
        3x3 matrix of reciprocal space vectors
    """
    a, b, c = cell[0], cell[1], cell[2]
    alpha = np.deg2rad(cell[3])
    beta = np.deg2rad(cell[4])
    gamma = np.deg2rad(cell[5])
    
    # Real space basis vectors
    va = np.array([a, 0, 0])
    vb = np.array([b * np.cos(gamma), b * np.sin(gamma), 0])
    
    Vc = np.sqrt(1 - np.cos(alpha)**2 - np.cos(beta)**2 - np.cos(gamma)**2 + 
                 2 * np.cos(alpha) * np.cos(beta) * np.cos(gamma))
    vc = np.array([c * np.cos(beta), 
                   c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma),
                   c * Vc])
    
    # Unit cell volume
    V = np.dot(va, np.cross(vb, vc))
    
    # Reciprocal space vectors
    astar = np.cross(vb, vc) / V
    bstar = np.cross(vc, va) / V
    cstar = np.cross(va, vb) / V
    
    return np.vstack((astar, bstar, cstar)).T


def load_mask_as_tensor(mask_path: str) -> torch.Tensor:
    """
    Load a CCP4 mask file and convert to boolean tensor.
    
    Args:
        mask_path: Path to CCP4 mask file
        
    Returns:
        Boolean tensor with mask data
    """
    mask_grid = gemmi.read_ccp4_map(mask_path)
    mask_grid.setup(0)  # Provide default value for setup
    mask_array = np.array(mask_grid.grid, copy=False) > 0.5
    return torch.tensor(mask_array, dtype=torch.bool)


def norm_diff_map(m: torch.Tensor) -> torch.Tensor:
    """
    Normalize a difference map by subtracting mean and dividing by standard deviation.
    
    Args:
        m: Input tensor (3D or 4D with batch dimension)
        
    Returns:
        Normalized tensor
    """
    # Handle different tensor dimensions
    if m.ndim == 3:
        # If 3D, assume no batch dimension
        m = m - torch.mean(m)
        m = m / (torch.std(m) + 1e-8)
    elif m.ndim == 4:
        # If 4D, keep batch dimension
        m = m - torch.mean(m, dim=(1, 2, 3), keepdim=True)
        m = m / (torch.std(m, dim=(1, 2, 3), keepdim=True) + 1e-8)
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {m.ndim}D")
    return m


def ensure_tensor_batched(tensor: torch.Tensor) -> torch.Tensor:
    """
    Ensure a tensor has a batch dimension.
    
    Args:
        tensor: Input tensor
        
    Returns:
        Tensor with batch dimension (if not already present)
    """
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    return tensor


def validate_hkl_indices(hkl: np.ndarray) -> None:
    """
    Validate Miller indices array format.
    
    Args:
        hkl: Miller indices array
        
    Raises:
        ValueError: If array format is invalid
    """
    if not isinstance(hkl, np.ndarray):
        raise ValueError("Miller indices must be a numpy array")
    
    if hkl.ndim != 2 or hkl.shape[1] != 3:
        raise ValueError("Miller indices must be (N, 3) array")
    
    if not np.issubdtype(hkl.dtype, np.integer):
        raise ValueError("Miller indices must be integers")


def validate_cell_parameters(cell: list) -> None:
    """
    Validate unit cell parameters.
    
    Args:
        cell: Unit cell parameters [a, b, c, alpha, beta, gamma]
        
    Raises:
        ValueError: If parameters are invalid
    """
    if len(cell) != 6:
        raise ValueError("Cell parameters must have 6 values: [a, b, c, alpha, beta, gamma]")
    
    a, b, c, alpha, beta, gamma = cell
    
    if any(x <= 0 for x in [a, b, c]):
        raise ValueError("Unit cell dimensions must be positive")
    
    if any(x <= 0 or x >= 180 for x in [alpha, beta, gamma]):
        raise ValueError("Unit cell angles must be between 0 and 180 degrees")
