"""Python wrapper for Interaction-Field CA CUDA kernel (v2, bug-fixed)."""
import torch
import numpy as np

try:
    from Cellular import _interaction
    _HAS_CUDA = True
except ImportError:
    _HAS_CUDA = False
    print("Interaction CUDA kernel not compiled.")


def update_interaction(state, resistance, excluded, pressure, boundary_field,
                        threshold=10, organ_standard_val=0, outrange_standard_val=160,
                        lambda_press=0.5, lambda_inv=0.3, lambda_boundary=0.5,
                        c_inv=1.0, T=1.0,
                        p_death=0.0, occupied_threshold=24, seed=42, step=0,
                        death_mode=False):
    """One step of Interaction-Field CA (V2, per GPT review).
    
    Args:
        state: (D,H,W) int32 tensor on CUDA
        resistance: (D,H,W) float32, image-derived resistance proxy (R_img)
        excluded: (D,H,W) uint8 (bit0=duct,bit1=vessel,bit2=extrapancreatic,bit3=extrapancreatic-hard)
        pressure: (D,H,W,26) int32 directional pressure
        boundary_field: (D,H,W) float32, pancreatic-boundary interaction field B_P
        lambda_press/lambda_inv/lambda_boundary: unit-consistent weights
        c_inv: base invasiveness
        T: softmax temperature (default 1.0, no temp/weight confound)
        death_mode: True => run P2C-style necrosis spread only
    """
    if not _HAS_CUDA:
        raise RuntimeError("Interaction CUDA kernel not available")
    
    _interaction.update_interaction(
        state, resistance, excluded, pressure, boundary_field,
        threshold, organ_standard_val, outrange_standard_val,
        lambda_press, lambda_inv, lambda_boundary, c_inv, T,
        p_death, occupied_threshold, seed, step, int(death_mode)
    )


def build_resistance_field(ct, pancreas_mask, duct_mask, vessel_mask, 
                            R_out=0.3, R_duct_wall=0.8, R_vessel_wall=0.8):
    """Build continuous resistance field from CT and anatomy.
    
    Returns:
        resistance: (D,H,W) float32, continuous resistance [0, inf)
        excluded: (D,H,W) uint8, bit0=duct_lumen, bit1=vessel_lumen
    """
    from scipy.ndimage import distance_transform_edt, sobel
    
    hu = ct.astype(np.float32)
    r_tissue = np.clip((hu - 80) / 150.0, 0.1, 1.0)
    
    # Gradient adds edge resistance
    grad = np.sqrt(sobel(hu, axis=0)**2 + sobel(hu, axis=1)**2 + sobel(hu, axis=2)**2)
    grad_norm = np.clip(grad / 50.0, 0, 1)
    r_tissue *= (1.0 + 0.5 * grad_norm)
    
    # Outside pancreas: uniform constant
    r_tissue[~pancreas_mask] = R_out
    
    # Duct wall interaction band
    if duct_mask.any():
        duct_dist = distance_transform_edt(~duct_mask)
        duct_wall = (duct_dist > 0) & (duct_dist <= 2) & pancreas_mask
        r_tissue[duct_wall] = R_duct_wall
    
    # Vessel wall interaction band
    if vessel_mask.any():
        vessel_dist = distance_transform_edt(~vessel_mask)
        vessel_wall = (vessel_dist > 0) & (vessel_dist <= 2) & pancreas_mask
        r_tissue[vessel_wall] = R_vessel_wall
    
    # Excluded mask (hard constraints)
    excluded = np.zeros(ct.shape, dtype=np.uint8)
    excluded[duct_mask & pancreas_mask] |= 0x01
    excluded[vessel_mask & pancreas_mask] |= 0x02
    
    return r_tissue.astype(np.float32), excluded


def allocate_tensors(shape, device='cuda'):
    """Allocate all tensors for Interaction-Field CA."""
    D, H, W = shape
    return {
        'state': torch.zeros((D, H, W), dtype=torch.int32, device=device),
        'resistance': torch.zeros((D, H, W), dtype=torch.float32, device=device),
        'excluded': torch.zeros((D, H, W), dtype=torch.uint8, device=device),
        'pressure': torch.zeros((D, H, W, 26), dtype=torch.int32, device=device),
        'boundary_field': torch.zeros((D, H, W), dtype=torch.float32, device=device),
    }
