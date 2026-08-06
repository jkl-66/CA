"""Field computation for condition-guided tumor synthesis.
Implements: F_T (tumor field), F_M (influence field), F_B (boundary field),
            U (warp field), and the local diffusion pipeline.

Based on the paper plan:
  boxed conditions = X_warp, F_T, F_M, F_B, M_P, ΔHU
  User controls = tumor_mask, α, ΔHU
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates, gaussian_filter


def compute_fields(tumor_mask, pancreas_mask=None, alpha=0.5, sigma_M=5, sigma_B=2):
    """Compute all condition fields from a tumor mask.
    
    Args:
        tumor_mask: (D,H,W) binary, 1=tumor
        pancreas_mask: (D,H,W) binary, 1=pancreas (optional, for warp)
        alpha: mass-effect strength [0,1]
        sigma_M: influence field spread (mm, default 5)
        sigma_B: boundary field spread (mm, default 2)
    
    Returns:
        dict with F_T, F_M, F_B, M_P, U, X_warp
    """
    tum = tumor_mask.astype(bool)
    
    # F_T: tumor occupancy field [0,1]
    dtt = distance_transform_edt(~tum)
    F_T = np.clip(dtt / 3.0, 0, 1).astype(np.float32)
    F_T[~tum] = 0
    
    # F_M: influence field (Gaussian falloff from tumor)
    dtt_all = distance_transform_edt(~tum)
    F_M = np.exp(-dtt_all**2 / (2 * sigma_M**2)).astype(np.float32)
    
    # F_B: boundary field (peaks at tumor edge)
    dtt_in = distance_transform_edt(~tum) * tum  # distance inward
    dtt_out = distance_transform_edt(tum) * (~tum)  # distance outward
    d_boundary = np.where(tum, dtt_in, -dtt_out)
    F_B = np.exp(-d_boundary**2 / sigma_B**2).astype(np.float32)
    
    # M_P: pancreas mask (as soft field)
    M_P = np.zeros_like(tum, dtype=np.float32)
    if pancreas_mask is not None:
        M_P = pancreas_mask.astype(np.float32)
    
    # U: warp field (displacement outward from tumor center)
    # n_T = direction from tumor center outward
    zs, ys, xs = np.where(tum)
    center = np.array([zs.mean(), ys.mean(), xs.mean()])
    Z, Y, X = np.mgrid[:tum.shape[0], :tum.shape[1], :tum.shape[2]]
    
    # Direction from tumor center to each voxel
    nz = (Z - center[0]) / (np.linalg.norm(np.stack([Z-center[0], Y-center[1], X-center[2]]), axis=0) + 1e-6)
    ny = (Y - center[1]) / (np.linalg.norm(np.stack([Z-center[0], Y-center[1], X-center[2]]), axis=0) + 1e-6)
    nx = (X - center[2]) / (np.linalg.norm(np.stack([Z-center[0], Y-center[1], X-center[2]]), axis=0) + 1e-6)
    
    displacement = alpha * F_M  # magnitude = alpha * influence
    U = np.stack([displacement * nz, displacement * ny, displacement * nx], axis=-1)
    
    # X_warp: warp the original CT
    # (this is done later with the actual CT volume)
    warp_grid = None  # computed externally
    
    return {
        'F_T': F_T,
        'F_M': F_M,
        'F_B': F_B,
        'M_P': M_P,
        'U': U,
        'tumor_mask': tumor_mask,
        'alpha': alpha,
    }


def apply_warp(ct, U):
    """Apply displacement field U to CT volume (3D interpolation)."""
    shape = ct.shape
    Z, Y, X = np.mgrid[:shape[0], :shape[1], :shape[2]]
    
    # New coordinates = original + displacement
    Z_new = Z + U[..., 0]
    Y_new = Y + U[..., 1]
    X_new = X + U[..., 2]
    
    coords = np.stack([Z_new, Y_new, X_new])
    warped = map_coordinates(ct, coords, order=1, mode='nearest')
    return warped.reshape(shape)


def get_repair_region(fields, epsilon=0.5):
    """Define the local repair region R = Dilate(T) ∪ {x: |U(x)|>ε}"""
    tum = fields['tumor_mask']
    U = fields['U']
    
    # Dilate tumor by 5mm
    dtt = distance_transform_edt(~tum.astype(bool))
    dilated = dtt <= 5
    
    # Region where displacement is significant
    disp_mag = np.sqrt((U**2).sum(axis=-1))
    displaced = disp_mag > epsilon
    
    R = dilated | displaced
    return R.astype(np.float32)


def prepare_condition_channels(ct, fields, delta_hu):
    """Package all conditions into a multi-channel tensor.
    
    Channels: X_warp, F_T, F_M, F_B, M_P, ΔHU (broadcast)
    """
    U = fields['U']
    X_warp = apply_warp(ct, U)
    
    delta_hu_map = np.full_like(ct, delta_hu, dtype=np.float32)
    
    cond = np.stack([
        X_warp,                    # 0: warped CT
        fields['F_T'],             # 1: tumor field
        fields['F_M'],             # 2: influence field
        fields['F_B'],             # 3: boundary field
        fields['M_P'],             # 4: pancreas mask
        delta_hu_map,              # 5: ΔHU map
    ], axis=0)
    
    # Repair region mask
    R = get_repair_region(fields)
    
    return cond, R
