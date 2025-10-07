"""
Input/Output functions for torch_fft package.

This module contains functions for reading and writing crystallographic
data formats, including CCP4 maps and structure factor files.
"""

import numpy as np
import gemmi
import torch


def write_map(density_array: np.ndarray, 
              cell_params: list, 
              output_path: str,
              spacegroup: str = "P1") -> None:
    """
    Write electron density array to CCP4 format.
    
    Args:
        density_array: 3D numpy array with electron density values
        cell_params: Unit cell parameters [a, b, c, alpha, beta, gamma]
        output_path: Path for output CCP4 file
        spacegroup: Space group symbol (default: P1)
    """
    # Ensure output path has .ccp4 extension
    if not output_path.endswith('.ccp4'):
        output_path += '.ccp4'
    
    # Create unit cell
    cell = gemmi.UnitCell(*cell_params)
    
    # Create space group
    sg = gemmi.SpaceGroup(spacegroup)
    
    # Create grid
    grid = gemmi.FloatGrid()
    grid.spacegroup = sg
    grid.set_unit_cell(cell)
    
    # Set grid dimensions and copy data
    nz, ny, nx = density_array.shape
    grid.set_size(nx, ny, nz)
    
    # Copy data (gemmi uses different axis order)
    grid_array = np.array(grid, copy=False)
    grid_array[:] = density_array.astype(np.float32)
    
    # Write to file
    ccp4 = gemmi.Ccp4()
    ccp4.grid = grid
    ccp4.update_ccp4_header()
    ccp4.write_ccp4_map(output_path)


def read_map(file_path: str) -> tuple[np.ndarray, list]:
    """
    Read CCP4 map file and return density array and cell parameters.
    
    Args:
        file_path: Path to CCP4 map file
        
    Returns:
        Tuple of (density_array, cell_parameters)
    """
    # Read the CCP4 map
    grid = gemmi.read_ccp4_map(file_path)
    grid.setup(0)  # Setup with default value
    
    # Extract density array
    density_array = np.array(grid.grid, copy=True)
    
    # Extract cell parameters
    cell = grid.unit_cell
    cell_params = [cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma]
    
    return density_array, cell_params


def read_structure_factors(file_path: str, 
                          amplitude_col: str = "F",
                          phase_col: str = "PHI",
                          sigma_col: str = None) -> dict:
    """
    Read structure factors from MTZ or CIF file.
    
    Args:
        file_path: Path to structure factor file
        amplitude_col: Column name for amplitudes
        phase_col: Column name for phases
        sigma_col: Column name for sigmas (optional)
        
    Returns:
        Dictionary with Miller indices, amplitudes, phases, and optionally sigmas
    """
    if file_path.endswith('.mtz'):
        return _read_mtz_structure_factors(file_path, amplitude_col, phase_col, sigma_col)
    elif file_path.endswith('.cif'):
        return _read_cif_structure_factors(file_path, amplitude_col, phase_col, sigma_col)
    else:
        raise ValueError("Unsupported file format. Use .mtz or .cif files.")


def _read_mtz_structure_factors(file_path: str,
                               amplitude_col: str,
                               phase_col: str,
                               sigma_col: str = None) -> dict:
    """Read structure factors from MTZ file."""
    mtz = gemmi.read_mtz_file(file_path)
    
    # Get Miller indices
    hkl = np.array([[h, k, l] for h, k, l in mtz.make_miller_array()])
    
    # Find required columns
    try:
        amp_col = mtz.column_with_label(amplitude_col)
        phase_col_obj = mtz.column_with_label(phase_col)
    except RuntimeError as e:
        raise ValueError(f"Required column not found: {e}")
    
    # Extract data
    amplitudes = np.array(amp_col.array)
    phases = np.array(phase_col_obj.array)
    
    result = {
        'hkl': hkl,
        'amplitudes': amplitudes,
        'phases': phases,
        'cell': [mtz.cell.a, mtz.cell.b, mtz.cell.c, 
                mtz.cell.alpha, mtz.cell.beta, mtz.cell.gamma],
        'spacegroup': str(mtz.spacegroup.hm)
    }
    
    # Add sigmas if requested
    if sigma_col:
        try:
            sigma_col_obj = mtz.column_with_label(sigma_col)
            result['sigmas'] = np.array(sigma_col_obj.array)
        except RuntimeError:
            print(f"Warning: Sigma column '{sigma_col}' not found")
    
    return result


def _read_cif_structure_factors(file_path: str,
                               amplitude_col: str,
                               phase_col: str,
                               sigma_col: str = None) -> dict:
    """Read structure factors from CIF file."""
    doc = gemmi.cif.read_file(file_path)
    block = doc.sole_block()
    
    # Extract Miller indices
    h_vals = [int(x) for x in block.find_values('_refln.index_h')]
    k_vals = [int(x) for x in block.find_values('_refln.index_k')]
    l_vals = [int(x) for x in block.find_values('_refln.index_l')]
    hkl = np.array(list(zip(h_vals, k_vals, l_vals)))
    
    # Extract amplitudes and phases
    amplitudes = np.array([float(x) for x in block.find_values(f'_refln.{amplitude_col}')])
    phases = np.array([float(x) for x in block.find_values(f'_refln.{phase_col}')])
    
    # Extract cell parameters
    cell_params = [
        float(block.find_value('_cell.length_a')),
        float(block.find_value('_cell.length_b')),
        float(block.find_value('_cell.length_c')),
        float(block.find_value('_cell.angle_alpha')),
        float(block.find_value('_cell.angle_beta')),
        float(block.find_value('_cell.angle_gamma'))
    ]
    
    result = {
        'hkl': hkl,
        'amplitudes': amplitudes,
        'phases': phases,
        'cell': cell_params,
        'spacegroup': block.find_value('_space_group.name_H-M_alt')
    }
    
    # Add sigmas if requested
    if sigma_col:
        try:
            sigmas = np.array([float(x) for x in block.find_values(f'_refln.{sigma_col}')])
            result['sigmas'] = sigmas
        except:
            print(f"Warning: Sigma column '{sigma_col}' not found")
    
    return result


def write_structure_factors(file_path: str,
                           hkl: np.ndarray,
                           amplitudes: np.ndarray,
                           phases: np.ndarray,
                           cell_params: list,
                           spacegroup: str,
                           sigmas: np.ndarray = None) -> None:
    """
    Write structure factors to MTZ file.
    
    Args:
        file_path: Output path for MTZ file
        hkl: Miller indices (N, 3)
        amplitudes: Structure factor amplitudes
        phases: Phase angles in degrees
        cell_params: Unit cell parameters
        spacegroup: Space group symbol
        sigmas: Optional sigma values
    """
    # Ensure output path has .mtz extension
    if not file_path.endswith('.mtz'):
        file_path += '.mtz'
    
    # Create MTZ structure
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = gemmi.SpaceGroup(spacegroup)
    mtz.set_cell_for_all(gemmi.UnitCell(*cell_params))
    
    # Add dataset
    mtz.add_dataset('HKL_base')
    
    # Add columns
    mtz.add_column('H', 'H')
    mtz.add_column('K', 'H') 
    mtz.add_column('L', 'H')
    mtz.add_column('F', 'F')
    mtz.add_column('PHI', 'P')
    
    if sigmas is not None:
        mtz.add_column('SIGF', 'Q')
    
    # Prepare data
    data = [hkl[:, 0], hkl[:, 1], hkl[:, 2], amplitudes, phases]
    if sigmas is not None:
        data.append(sigmas)
    
    # Set data
    mtz.set_data(np.column_stack(data))
    mtz.write_to_file(file_path)


def tensor_to_numpy_safe(tensor: torch.Tensor) -> np.ndarray:
    """
    Safely convert PyTorch tensor to numpy array.
    
    Args:
        tensor: PyTorch tensor
        
    Returns:
        Numpy array
    """
    if tensor.requires_grad:
        tensor = tensor.detach()
    
    if tensor.is_cuda:
        tensor = tensor.cpu()
    
    return tensor.numpy()


def numpy_to_tensor_safe(array: np.ndarray, 
                        device: str = 'cpu',
                        dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Safely convert numpy array to PyTorch tensor.
    
    Args:
        array: Numpy array
        device: Target device for tensor
        dtype: Target dtype for tensor
        
    Returns:
        PyTorch tensor
    """
    tensor = torch.from_numpy(array.copy())
    tensor = tensor.to(device=device, dtype=dtype)
    return tensor
