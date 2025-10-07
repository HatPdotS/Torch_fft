"""
Data processing functions for torch_fft package.

This module contains functions for processing crystallographic data,
including French-Wilson transformation, scaling, and Gaussian filtering.
"""

import torch
import numpy as np
import math


def simple_french_wilson(I: torch.Tensor) -> torch.Tensor:
    """
    Legacy, non-sigma version: clamp-and-sqrt.

    Kept for backward compatibility. Prefer french_wilson_smooth for a
    differentiable variant that also handles sigmas.
    
    Args:
        I: Intensity tensor
        
    Returns:
        Structure factor amplitudes
    """
    I = torch.clamp(I, min=0)
    return torch.sqrt(I)


def french_wilson_smooth(I: torch.Tensor,
                         sigI: torch.Tensor | None = None,
                         beta: float = 10.0,
                         eps: float = 1e-12) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Differentiable French-Wilson style conversion from I(±σI) to |F|(±σF).

    - Uses a sharp softplus to smoothly clamp negative intensities: I+ = sp_beta(I).
    - Amplitude: |F| = sqrt(I+ + eps).
    - If σI is provided, propagates uncertainty via the chain rule:
        d|F|/dI = 0.5 / sqrt(I+ + eps) * sigmoid(beta * I)
        σF ≈ σI * d|F|/dI

    Args:
        I: Tensor of intensities.
        sigI: Optional tensor of intensity uncertainties (same shape as I).
        beta: Softplus sharpness. Larger -> closer to relu while staying smooth.
        eps: Numerical epsilon inside sqrt for stability.

    Returns:
        |F| if sigI is None, else a tuple (|F|, σF).
    """
    if not torch.is_tensor(I):
        I = torch.tensor(I, dtype=torch.float32)
    device, dtype = I.device, I.dtype

    # Smooth non-negative intensities via softplus with scaling to preserve units
    sp = torch.nn.functional.softplus(I * beta) / beta
    Famp = torch.sqrt(sp + eps)

    if sigI is None:
        return Famp

    if not torch.is_tensor(sigI):
        sigI = torch.tensor(sigI, dtype=dtype, device=device)
    else:
        sigI = sigI.to(device=device, dtype=dtype)

    dIpos_dI = torch.sigmoid(beta * I)                  # d(sp)/dI
    dFdI = 0.5 * torch.rsqrt(sp + eps) * dIpos_dI       # chain rule
    sigF = sigI * dFdI
    return Famp, sigF


def binwise_scaling_amplitudes(F1: torch.Tensor,
                               sigF1: torch.Tensor,
                               F2: torch.Tensor,
                               hkls: np.ndarray,
                               cell: list,
                               nbins: int = 100,
                               optimize: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply binwise scaling to structure factor amplitudes.
    
    Args:
        F1: First set of structure factors to be scaled
        sigF1: Uncertainties for F1
        F2: Reference structure factors
        hkls: Miller indices
        cell: Unit cell parameters
        nbins: Number of resolution bins
        optimize: Whether to optimize scales using gradient descent
        
    Returns:
        Tuple of (scaled F1, scaled sigF1)
    """
    from .utils import get_resolution
    
    res = get_resolution(hkls, cell)
    idx = np.argsort(res)
    N = len(idx)
    binsize = N // nbins + 1

    # Ensure F1, sigF1, F2 are (B, N)
    if F1.ndim == 1:
        F1 = F1.unsqueeze(0)
    if sigF1.ndim == 1:
        sigF1 = sigF1.unsqueeze(0)
    if F2.ndim == 1:
        F2 = F2.unsqueeze(0)

    device = F1.device
    dtype = F1.dtype
    idx_t = torch.as_tensor(idx, device=device, dtype=torch.long)

    # Assign bin ids along the sorted order, then scatter back to original order
    bin_id = torch.empty(N, dtype=torch.long, device=device)
    bin_id[idx_t] = torch.arange(N, device=device) // binsize
    bin_id.clamp_max_(nbins - 1)

    # Create one-hot encoding for bins (this preserves gradients)
    bin_id_expanded_F1 = bin_id.unsqueeze(0).expand(F1.shape[0], -1)  # (B, N)
    bin_id_expanded_F2 = bin_id.unsqueeze(0).expand(F2.shape[0], -1)  # (B, N)
    
    # Initialize tensors for scatter operations
    F1_sum = torch.zeros((F1.shape[0], nbins), dtype=dtype, device=device)
    F2_sum = torch.zeros((F2.shape[0], nbins), dtype=dtype, device=device)
    counts = torch.zeros((F1.shape[0], nbins), dtype=dtype, device=device)
    
    # Use scatter_add to accumulate sums (preserves gradients)
    F1_sum = F1_sum.scatter_add(1, bin_id_expanded_F1, F1)
    F2_sum = F2_sum.scatter_add(1, bin_id_expanded_F2, F2)
    
    # Count samples per bin using float tensor to preserve gradients
    ones = torch.ones_like(F2, dtype=dtype)
    counts = counts.scatter_add(1, bin_id_expanded_F2, ones)
    counts = torch.clamp(counts, min=1.0)  # Avoid division by zero
    
    # Compute means
    F1_mean = F1_sum / counts
    F2_mean = F2_sum / counts

    estimate_bin_scales = F2_mean / (F1_mean + 1e-12)
    
    if optimize:
        bin_scales = estimate_bin_scales.clone().requires_grad_(True)
        
        def loss(bin_scales, F1, F2, bin_id):
            # F1, F2: (B, N), bin_scales: (B, nbins), bin_id: (N,)
            scaled = F1 * bin_scales[:, bin_id]
            l = torch.mean(torch.abs(scaled - F2))
            return l
            
        optimizer = torch.optim.Adam([bin_scales], lr=5e-2)
        for i in range(20):
            optimizer.zero_grad()
            l = loss(bin_scales, F1, F2, bin_id)
            l.backward()
            optimizer.step()

        F1_scaled = F1 * bin_scales.detach()[:, bin_id]
        sigF1_scaled = sigF1 * bin_scales.detach()[:, bin_id]
    else:
        F1_scaled = F1 * estimate_bin_scales[:, bin_id]
        sigF1_scaled = sigF1 * estimate_bin_scales[:, bin_id]
        
    return F1_scaled, sigF1_scaled


def gaussian_3d_correlation(tensor: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Correlate a 3D tensor with a Gaussian kernel of given sigma (in voxels).
    
    This function creates a 3D Gaussian kernel and performs correlation using FFT
    for efficient computation. The correlation is equivalent to convolution with
    the Gaussian kernel.
    
    Args:
        tensor: Input 3D tensor of shape (D, H, W) or (B, D, H, W)
        sigma: Standard deviation of the Gaussian kernel in voxels
        
    Returns:
        Correlated tensor of the same shape as input
    """
    if not torch.is_tensor(tensor):
        tensor = torch.tensor(tensor, dtype=torch.float32)
    
    # Handle batch dimension
    original_shape = tensor.shape
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)  # Add batch dimension
        batch_added = True
    elif tensor.ndim == 4:
        batch_added = False
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {tensor.ndim}D")
    
    batch_size, depth, height, width = tensor.shape
    device = tensor.device
    dtype = tensor.dtype
    
    # Create 3D Gaussian kernel
    # Calculate kernel size (6*sigma is typically sufficient for good approximation)
    kernel_size = int(6 * sigma + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1  # Ensure odd size for proper centering
    
    # Create coordinate grids centered at kernel center
    center = kernel_size // 2
    z = torch.arange(kernel_size, device=device, dtype=dtype) - center
    y = torch.arange(kernel_size, device=device, dtype=dtype) - center
    x = torch.arange(kernel_size, device=device, dtype=dtype) - center
    
    # Create 3D meshgrid
    Z, Y, X = torch.meshgrid(z, y, x, indexing='ij')
    
    # Calculate Gaussian kernel
    # G(x,y,z) = exp(-(x² + y² + z²) / (2σ²))
    gaussian_kernel = torch.exp(-(X**2 + Y**2 + Z**2) / (2 * sigma**2))
    
    # Normalize kernel
    gaussian_kernel = gaussian_kernel / gaussian_kernel.sum()
    
    # Pad kernel to match tensor size for FFT-based correlation
    kernel_padded = torch.zeros(depth, height, width, device=device, dtype=dtype)
    
    # Place kernel at corner for FFT correlation (equivalent to center placement after FFT)
    d_start = (depth - kernel_size) // 2
    h_start = (height - kernel_size) // 2
    w_start = (width - kernel_size) // 2
    
    kernel_padded[d_start:d_start+kernel_size, 
                  h_start:h_start+kernel_size, 
                  w_start:w_start+kernel_size] = gaussian_kernel
    
    # Shift kernel for proper FFT correlation
    kernel_padded = torch.roll(kernel_padded, shifts=(depth//2, height//2, width//2), dims=(0, 1, 2))
    
    # Perform FFT-based correlation for each batch
    result = torch.zeros_like(tensor)
    kernel_fft = torch.fft.fftn(kernel_padded)
    
    for b in range(batch_size):
        # FFT of input tensor
        tensor_fft = torch.fft.fftn(tensor[b])
        
        # Correlation in frequency domain (multiplication)
        # For correlation, we use conjugate of kernel: corr(f,g) = ifft(fft(f) * conj(fft(g)))
        corr_fft = tensor_fft * torch.conj(kernel_fft)
        
        # Inverse FFT to get correlation result
        result[b] = torch.real(torch.fft.ifftn(corr_fft))
    
    # Remove batch dimension if it was added
    if batch_added:
        result = result.squeeze(0)
    
    return result
