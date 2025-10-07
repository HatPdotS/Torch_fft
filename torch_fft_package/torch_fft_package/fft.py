"""
Main FFT class for torch_fft package.

This module contains the core torch_fft class for handling structure factor
transformations and electron density calculations.
"""

import torch
import numpy as np
import math
import gemmi
from SFC_Torch import symmetry

from .processing import french_wilson_smooth
from .utils import validate_hkl_indices, validate_cell_parameters


class TorchFFT:
    """
    Main class for handling structure factor to electron density transformations.
    
    This class provides functionality to:
    - Convert between intensities and structure factors
    - Place structure factors on reciprocal space grids
    - Perform FFT to obtain electron density maps
    - Handle crystallographic symmetry
    """
    
    def __init__(self, 
                 hkls: np.ndarray,
                 cell: list,
                 phases: torch.Tensor,
                 spacegroup: str,
                 I: torch.Tensor | None = None,
                 F: torch.Tensor | None = None,
                 sigI: torch.Tensor | None = None,
                 grid_size: tuple | list | None = None,
                 max_res: float = 1.7):
        """
        Initialize the TorchFFT class.
        
        Args:
            hkls: Miller indices as numpy array (N, 3)
            cell: Unit cell parameters [a, b, c, alpha, beta, gamma]
            phases: Phase angles in radians or degrees (auto-detected)
            spacegroup: Space group symbol or gemmi.SpaceGroup object
            I: Intensity data (optional if F provided)
            F: Structure factor amplitudes (optional if I provided)
            sigI: Intensity uncertainties (optional)
            grid_size: Grid dimensions for FFT (optional, auto-calculated)
            max_res: Maximum resolution for auto-grid sizing
        """
        # Validate inputs
        validate_hkl_indices(hkls)
        validate_cell_parameters(cell)
        
        # Handle spacegroup
        if not isinstance(spacegroup, gemmi.SpaceGroup):
            self.spacegroup = gemmi.SpaceGroup(spacegroup)
        else:
            self.spacegroup = spacegroup
            
        # Robust phase handling: auto-detect degrees vs radians
        self.phases = phases
        if self.phases.ndim == 1:
            self.phases = self.phases.unsqueeze(0)
            
        try:
            maxabs = torch.as_tensor(self.phases).abs().max().item()
            if maxabs > (2.0 * math.pi * 1.01):
                self.phases = torch.deg2rad(self.phases)
        except Exception:
            pass

        # Handle F/I/sigI: ensure (B, N) format
        if F is None:
            if I is not None:
                self.I = I if I.ndim == 2 else I.unsqueeze(0)
                self.sigI = None
                if sigI is not None:
                    self.sigI = sigI if sigI.ndim == 2 else sigI.unsqueeze(0)
                    
                if self.sigI is not None:
                    Famp, sigF = french_wilson_smooth(self.I, self.sigI)
                    self.F = Famp
                    self.sigF = sigF
                else:
                    self.F = french_wilson_smooth(self.I)
            else:
                raise ValueError("Either I or F must be provided.")
        else:
            self.F = F if F.ndim == 2 else F.unsqueeze(0)

        # Create structure factors: (B, N)
        self.structure_factor = self.F * torch.exp(1j * self.phases)
        self.hkls_not_expanded = hkls
        
        # Expand to P1 using symmetry operations
        hkls_b, self.structure_factor = symmetry.expand_to_p1(
            self.spacegroup, 
            self.hkls_not_expanded.copy(), 
            self.structure_factor,
            Batch=True, 
            dmin_mask=None
        )

        self.hkls = torch.tensor(hkls_b, dtype=torch.int32)
        self.cell = cell

        # Set up grid size
        if grid_size is None:
            self.grid_size = (np.floor(np.array(cell[:3]) / max_res * 3)).astype(int)
        else:
            self.grid_size = np.array(grid_size, dtype=int)

        # Ensure grid is large enough to place all Miller indices without aliasing
        hkl_abs_max = np.max(np.abs(self.hkls.cpu().numpy()), axis=0)
        min_grid = 2 * hkl_abs_max + 1
        self.grid_size = np.maximum(self.grid_size, min_grid).astype(int)

    def place_on_grid(self, enforce_hermitian: bool = True) -> torch.Tensor:
        """
        Place structure factors on reciprocal space grid.
        
        Args:
            enforce_hermitian: Whether to enforce Hermitian symmetry
            
        Returns:
            Complex tensor of shape (B, Nx, Ny, Nz) with structure factors
        """
        return self._place_on_grid_impl(enforce_hermitian=enforce_hermitian)

    def _place_on_grid_impl(self, enforce_hermitian: bool = True) -> torch.Tensor:
        """
        Vectorized placement of batched structure factors on reciprocal-space grid.
        
        Args:
            enforce_hermitian: Whether to enforce Hermitian symmetry
            
        Returns:
            Complex tensor grid of structure factors
        """
        assert hasattr(self, 'structure_factor') and hasattr(self, 'hkls'), "Missing inputs"
        assert len(self.grid_size) == 3, "grid_size must be (Nx,Ny,Nz)"
        
        B = self.structure_factor.shape[0]
        device = self.structure_factor.device
        dtype = self.structure_factor.dtype
        Nx, Ny, Nz = [int(x) for x in self.grid_size]
        N = self.hkls.shape[0]
        
        # Prepare Miller indices and linear indices
        hkls = self.hkls.to(device=device)
        h = hkls[:, 0].to(torch.int64)
        k = hkls[:, 1].to(torch.int64)
        l = hkls[:, 2].to(torch.int64)
        
        hi = torch.remainder(h, Nx)
        ki = torch.remainder(k, Ny)
        li = torch.remainder(l, Nz)
        lin = (hi * (Ny * Nz) + ki * Nz + li).to(torch.int64)  # (N,)
        
        # Prepare structure factors: (B, N)
        vals = self.structure_factor.to(device=device, dtype=dtype)  # (B, N)
        
        # Vectorized scatter-add to grid
        grid = torch.zeros((B, Nx * Ny * Nz), dtype=dtype, device=device)
        grid = grid.index_add(1, lin, vals)  # (B, Nx*Ny*Nz)
        
        if enforce_hermitian:
            hi_sym = torch.remainder(-h, Nx)
            ki_sym = torch.remainder(-k, Ny)
            li_sym = torch.remainder(-l, Nz)
            lin_sym = (hi_sym * (Ny * Nz) + ki_sym * Nz + li_sym).to(torch.int64)
            vals_conj = torch.conj(vals)
            grid = grid.index_add(1, lin_sym, vals_conj)
            
        grid = grid.view(B, Nx, Ny, Nz)
        self.grid = grid
        return self.grid

    def fft(self) -> torch.Tensor:
        """
        Perform FFT to obtain real space electron density.
        
        Returns:
            Real-valued tensor of electron density
            
        Raises:
            ValueError: If grid not initialized
        """
        if not hasattr(self, 'grid'):
            raise ValueError("Grid not initialized. Call place_on_grid() first.")
            
        rs = torch.fft.ifftn(self.grid, dim=(1, 2, 3)).real
        rs = torch.flip(rs, dims=(1, 2, 3))
        rs = torch.roll(rs, shifts=(1, 1, 1), dims=(1, 2, 3))
        self.real_space_grid = rs
        return self.real_space_grid

    def write_grid_to_ccp4(self, pathout: str) -> None:
        """
        Write electron density grid to CCP4 format.
        
        Args:
            pathout: Output path for CCP4 file(s)
            
        Raises:
            ValueError: If FFT not computed
        """
        if not hasattr(self, 'real_space_grid'):
            raise ValueError("FFT not computed. Call fft() first.")
            
        from .io import write_map
        
        if not pathout.endswith('.ccp4'):
            pathout += '.ccp4'
            
        for i in range(self.real_space_grid.shape[0]):
            out = pathout.replace('.ccp4', f'_{i}.ccp4')
            arr = self.real_space_grid[i]
            write_map(arr.detach().cpu().numpy().astype(np.float32), self.cell, out)

    def get_grid_info(self) -> dict:
        """
        Get information about the current grid setup.
        
        Returns:
            Dictionary with grid information
        """
        info = {
            'grid_size': self.grid_size.tolist(),
            'cell_parameters': self.cell,
            'spacegroup': str(self.spacegroup.hm),
            'num_reflections': len(self.hkls_not_expanded),
            'num_expanded_reflections': len(self.hkls) if hasattr(self, 'hkls') else None,
            'batch_size': self.structure_factor.shape[0] if hasattr(self, 'structure_factor') else None
        }
        return info

    def get_resolution_range(self) -> tuple[float, float]:
        """
        Get the resolution range of the data.
        
        Returns:
            Tuple of (min_resolution, max_resolution) in Angstroms
        """
        from .utils import get_resolution
        
        resolutions = get_resolution(self.hkls_not_expanded, self.cell)
        return float(np.min(resolutions)), float(np.max(resolutions))
