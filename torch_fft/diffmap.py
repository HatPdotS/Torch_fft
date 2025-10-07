"""
Difference map class for torch_fft package.

This module contains the TorchDiffMap class for computing and refining
electron density difference maps.
"""

import torch
import numpy as np
from SFC_Torch import symmetry

from .fft import TorchFFT
from .processing import french_wilson_smooth, binwise_scaling_amplitudes, gaussian_3d_correlation
from .utils import load_mask_as_tensor


class TorchDiffMap(TorchFFT):
    """
    Class for computing and refining electron density difference maps.
    
    This class extends TorchFFT to handle difference map calculations
    between two datasets, with optional phase refinement capabilities.
    """
    
    def __init__(self, 
                 hkls: np.ndarray,
                 cell: list,
                 phases: torch.Tensor,
                 spacegroup: str,
                 I1: torch.Tensor,
                 sigI1: torch.Tensor,
                 I2: torch.Tensor,
                 sigI2: torch.Tensor,
                 weighting_mode: str = 'bayesian',
                 should_I_refine_scales: bool = False,
                 grid_size: tuple | list | None = None):
        """
        Initialize the TorchDiffMap class.
        
        Args:
            hkls: Miller indices as numpy array (N, 3)
            cell: Unit cell parameters [a, b, c, alpha, beta, gamma]
            phases: Phase angles for the difference map
            spacegroup: Space group symbol or gemmi.SpaceGroup object
            I1: First intensity dataset
            sigI1: Uncertainties for I1
            I2: Second intensity dataset
            sigI2: Uncertainties for I2
            weighting_mode: Weighting scheme ('bayesian' or 'simple_bayesian')
            should_I_refine_scales: Whether to optimize scaling factors
            grid_size: Grid dimensions for FFT (optional)
        """
        # Support batched I1/I2: (N,) or (B, N)
        self.I1 = I1 if I1.ndim == 2 else I1.unsqueeze(0)
        self.I2 = I2 if I2.ndim == 2 else I2.unsqueeze(0)
        self.I2 = self.I2.to(device=self.I1.device, dtype=self.I1.dtype)
        
        sigI1 = sigI1 if sigI1.ndim == 2 else sigI1.unsqueeze(0)
        sigI2 = sigI2 if sigI2.ndim == 2 else sigI2.unsqueeze(0)

        # Convert intensities to structure factors
        self.F1_unscaled, sigF1 = french_wilson_smooth(self.I1, sigI1)
        self.F2, sigF2 = french_wilson_smooth(self.I2, sigI2)
        
        # Apply scaling
        if should_I_refine_scales:
            print('Refining scales, don\'t do this if you want to backpropagate through I')
            self.F1, sigF1 = binwise_scaling_amplitudes(
                self.F1_unscaled, sigF1, self.F2, hkls, cell, optimize=True
            )
        else:
            self.F1, sigF1 = binwise_scaling_amplitudes(
                self.F1_unscaled, sigF1, self.F2, hkls, cell, optimize=False
            )
            
        # Compute difference
        self.F = self.F1 - self.F2
        sigF = torch.sqrt(sigF1 ** 2 + sigF2 ** 2 + 1e-4)
        
        # Apply weighting
        if weighting_mode == 'bayesian':
            w = 1 + self.F ** 2 / torch.abs(self.F).mean() ** 2 + sigF ** 2 / torch.mean(sigF) ** 2
            w = 1.0 / torch.clamp(w, min=1e-6)
        elif weighting_mode == 'simple_bayesian':
            w = 1 + (sigF ** 2) / torch.mean(sigF) ** 2
            w = 1.0 / torch.clamp(w, min=1e-6)
        else:
            raise ValueError(f"Unknown weighting mode: {weighting_mode}")
            
        self.w = w / torch.mean(w)
        self.F = self.F * self.w
        
        # Initialize parent class
        super().__init__(hkls, cell, phases, spacegroup, F=self.F, grid_size=grid_size)

    def set_masks(self, ROI_mask: str, Protein_mask: str) -> None:
        """
        Set region of interest and protein masks for refinement.
        
        Args:
            ROI_mask: Path to ROI mask file
            Protein_mask: Path to protein mask file
        """
        self.ROI_mask = load_mask_as_tensor(ROI_mask)
        self.Protein_mask = load_mask_as_tensor(Protein_mask)
        self.grid_size = self.ROI_mask.shape
        assert self.ROI_mask.shape == self.Protein_mask.shape, "Mask shape mismatch"

    def refine_phases(self, niter: int, batch_idx: int = 0) -> None:
        """
        Refine phases using gradient-based optimization.
        
        Args:
            niter: Number of refinement iterations
            batch_idx: Batch index to refine (for batched data)
        """
        self.d_phase = torch.zeros_like(
            self.phases[batch_idx], 
            requires_grad=True, 
            device=self.phases.device
        )
        self.w = self.w.clone().detach().requires_grad_(True)
        self.phase_optimizer = torch.optim.Adam([self.d_phase], lr=0.01)
        
        for i in range(niter):
            self.phase_optimizer.zero_grad()
            loss = self.loss(batch_idx=batch_idx)
            
            with torch.no_grad():
                print(f"Iter {i}: Loss={loss.item():.6f}, "
                      f"Phase std={self.d_phase.std().item():.6f}, "
                      f"Weight mean={self.w.mean().item():.6f}")
                      
            loss.backward()
            self.phase_optimizer.step()

    def phase_penalty(self) -> torch.Tensor:
        """
        Compute phase penalty term for regularization.
        
        Returns:
            Phase penalty value
        """
        return torch.mean((self.d_phase) ** 2)

    def TV_loss(self) -> torch.Tensor:
        """
        Compute total variation loss for regularization.
        
        Returns:
            Total variation loss value
        """
        real_space_rolled = torch.roll(
            self.real_space_grid, 
            shifts=(1, 1, 1), 
            dims=(1, 2, 3)
        )
        diff = self.real_space_grid - real_space_rolled
        return torch.mean(torch.abs(diff))
    
    def conv_loss(self, sigma: float = 2.5) -> torch.Tensor:
        """
        Compute convolution-based loss for smoothness regularization.
        
        Args:
            sigma: Standard deviation for Gaussian kernel
            
        Returns:
            Convolution loss value
        """
        real_space_convoluted = gaussian_3d_correlation(self.real_space_grid, sigma=sigma)
        diff = self.real_space_grid - real_space_convoluted
        return torch.mean(torch.abs(diff))

    def loss(self, batch_idx: int = 0) -> torch.Tensor:
        """
        Compute total loss for phase refinement.
        
        Args:
            batch_idx: Batch index for loss calculation
            
        Returns:
            Total loss value
        """
        self.calc_ED_phase_corrected(batch_idx=batch_idx)
        TV_loss = torch.log(self.conv_loss(sigma=1))
        return TV_loss

    def calc_ED_phase_corrected(self, batch_idx: int = 0) -> None:
        """
        Calculate electron density with phase corrections.
        
        Args:
            batch_idx: Batch index for calculation
        """
        f1 = self.F1 * torch.exp(1j * (self.phases + self.d_phase))
        f2 = self.F2 * torch.exp(1j * self.phases)
        f = f1 - f2
        
        w = self.w / self.w.mean()
        f = f * w
        
        _, sf = symmetry.expand_to_p1(
            self.spacegroup, 
            self.hkls_not_expanded.copy(), 
            f, 
            dmin_mask=None,
            Batch=True
        )
        
        self.structure_factor = torch.as_tensor(sf)
        self.place_on_grid()
        self.fft()

    def write_out_phase_corrected(self, path: str) -> None:
        """
        Write phase-corrected electron density to file.
        
        Args:
            path: Output path for the corrected map
        """
        self.calc_ED_phase_corrected()
        self.write_grid_to_ccp4(path)

    def get_difference_stats(self) -> dict:
        """
        Get statistics about the difference map.
        
        Returns:
            Dictionary with difference map statistics
        """
        stats = {
            'mean_F_diff': torch.mean(torch.abs(self.F)).item(),
            'std_F_diff': torch.std(torch.abs(self.F)).item(),
            'mean_weight': torch.mean(self.w).item(),
            'std_weight': torch.std(self.w).item(),
            'F1_mean': torch.mean(self.F1).item(),
            'F2_mean': torch.mean(self.F2).item(),
        }
        
        if hasattr(self, 'real_space_grid'):
            stats.update({
                'map_mean': torch.mean(self.real_space_grid).item(),
                'map_std': torch.std(self.real_space_grid).item(),
                'map_min': torch.min(self.real_space_grid).item(),
                'map_max': torch.max(self.real_space_grid).item(),
            })
            
        return stats

    def apply_mask_to_map(self, mask_type: str = 'ROI') -> torch.Tensor:
        """
        Apply mask to the real space grid.
        
        Args:
            mask_type: Type of mask to apply ('ROI' or 'Protein')
            
        Returns:
            Masked real space grid
            
        Raises:
            ValueError: If mask not set or invalid mask type
        """
        if not hasattr(self, 'real_space_grid'):
            raise ValueError("Real space grid not computed. Call fft() first.")
            
        if mask_type == 'ROI':
            if not hasattr(self, 'ROI_mask'):
                raise ValueError("ROI mask not set. Call set_masks() first.")
            mask = self.ROI_mask
        elif mask_type == 'Protein':
            if not hasattr(self, 'Protein_mask'):
                raise ValueError("Protein mask not set. Call set_masks() first.")
            mask = self.Protein_mask
        else:
            raise ValueError(f"Invalid mask type: {mask_type}")
            
        masked_grid = self.real_space_grid * mask.float()
        return masked_grid
