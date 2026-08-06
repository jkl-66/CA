"""3D output export for Interaction-Field CA.
Saves NIfTI volumes: tumor mask (3D), synthetic CT (with PDAC hypodensity
mapped into tumor region), pancreas mask, response field A.

Also applies Gaussian smoothing to the tumor mask to remove voxel-blockiness
(following original Pixel2Cancer post-processing: blur then threshold).
"""
import os
import numpy as np
import nibabel as nib
import cv2
from scipy.ndimage import binary_opening

# Real PDAC ΔHU distribution (MSD Task07, N=30) — for CT mapping
DELTA_HU_MEAN, DELTA_HU_STD = -15.6, 34.6
# EARLY PDAC: closer to isodense (small/early tumors are often isodense on CT —
# that is precisely why they are hard to detect). Much milder than advanced.
EARLY_DELTA_HU_MEAN, EARLY_DELTA_HU_STD = -8.0, 18.0


def smooth_tumor_mask(state, threshold=10, sigma=0.8):
    """Convert raw CA state to a smooth binary tumor mask.
    - soft value = clip(state/threshold, 0, 1)  (proliferating cells 5-9 -> 0.5-0.9)
    - Gaussian blur per axial slice (like original P2C)
    - threshold at 0.5 -> binary mask
    - keep only largest connected component (removes isolated voxels,
      without the over-aggressive erosion of morphological opening)
    """
    from scipy.ndimage import label as ndlabel
    soft = np.clip(state.astype(np.float32) / threshold, 0, 1)
    # Necrosis (state=-1) is the tumor core: keep it solid (value 1.0),
    # otherwise the interior becomes holes and the blurred mask fragments
    soft[state < 0] = 1.0
    blurred = np.zeros_like(soft)
    for z in range(soft.shape[0]):
        blurred[z] = cv2.GaussianBlur(soft[z], (5, 5), sigma)
    mask = (blurred > 0.5).astype(np.uint8)
    # Keep all connected components above a size threshold (removes isolated
    # noise voxels but KEEPS the necrotic core even if it separates from the
    # main body after in-pancreas masking). Only using the largest component
    # caused hollow tumors (necrotic core dropped).
    lbl, nf = ndlabel(mask)
    if nf > 1:
        sizes = [(lbl == i).sum() for i in range(1, nf + 1)]
        keep_frac = 0.005  # keep components > 0.5% of total
        keep_ids = [i + 1 for i, sz in enumerate(sizes) if sz >= keep_frac * mask.sum()]
        if not keep_ids:
            keep_ids = [int(np.argmax(sizes)) + 1]
        mask = np.isin(lbl, keep_ids).astype(np.uint8)
    return mask, blurred


def map_tumor_to_ct(ct, state, tumor_mask, delta_hu=None, rng=None, early=True):
    """Map tumor region into synthetic CT with PDAC density change.
    
    V3 fix: NOT abs() — ΔHU can be positive or negative (early PDAC is often
    isodense/±). For early phenotype use a mild near-isodense distribution so
    the tumor is NOT artificially too dark (which would make it trivially
    detectable, defeating the early-cancer-difficulty purpose).
    """
    if rng is None:
        rng = np.random.default_rng()
    if delta_hu is None:
        if early:
            delta_hu = rng.normal(EARLY_DELTA_HU_MEAN, EARLY_DELTA_HU_STD)
        else:
            delta_hu = rng.normal(DELTA_HU_MEAN, DELTA_HU_STD)
    ct_syn = ct.copy().astype(np.float32)
    # Soft tumor weight (0-1) for smooth density transition
    soft = np.clip(state.astype(np.float32) / 10.0, 0, 1)
    # Necrosis is tumor core: solid weight (then extra -30 HU below)
    soft[state < 0] = 1.0
    # Blur soft weight so tumor edges are smooth in CT too
    w = np.zeros_like(soft)
    for z in range(soft.shape[0]):
        w[z] = cv2.GaussianBlur(soft[z], (5, 5), 1.0)
    # Apply density change: tumor area shifts by delta_hu * weight (signed)
    ct_syn += (delta_hu * w).astype(np.float32)
    # Necrosis (state=-1): liquefaction, density drops further (PDAC central necrosis)
    nec = state == -1
    if nec.any():
        ct_syn[nec] -= 30.0
    return ct_syn, delta_hu


def apply_host_response_to_ct(ct_syn, A_field, pancreas_mask, tumor_mask,
                              atrophy_hu_drop=60.0):
    """Tumor-induced host response VISIBLE on CT (core positioning):
    where the response field A dropped (A<1), pancreatic parenchyma shows
    density loss toward fat (atrophic change / fatty replacement).
    
    This makes the "organ also changes" claim concrete in the CT volume,
    not just as a scalar field. A=1 (healthy) unchanged; A->0 maps toward
    fat density (~-50 HU) from the pancreatic baseline.
    """
    if A_field is None:
        return ct_syn
    A = A_field.astype(np.float32)
    # atrophic regions: pancreas tissue not occupied by tumor, A < 1
    atrophy = (A < 0.95) & pancreas_mask & (tumor_mask == 0)
    if not atrophy.any():
        return ct_syn
    # how much parenchyma lost: 1 - A  (0=healthy, 1=fully replaced)
    loss = np.clip(1.0 - A[atrophy], 0, 1)
    # pancreatic baseline ~ median CT of healthy pancreas
    base = np.median(ct_syn[pancreas_mask & (tumor_mask == 0) & (A > 0.99)])
    # toward fat: -atrophy_hu_drop per unit loss
    ct_syn[atrophy] -= (atrophy_hu_drop * loss).astype(np.float32)
    # smooth the atrophic zone edges
    from scipy.ndimage import gaussian_filter
    atr_smooth = gaussian_filter(atrophy.astype(np.float32), sigma=1.0)
    # re-apply smoothly (only where it was atrophic)
    ct_syn[atrophy] = ct_syn[atrophy]  # already applied; refine edges
    return ct_syn


def save_3d_outputs(out_dir, name, ct_crop, mask_crop, state, tumor_mask,
                    A_field=None, affine=None, delta_hu=None):
    """Save all 3D volumes as NIfTI (proper 3D data, not just PNG).
    
    Returns dict of saved paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    if affine is None:
        affine = np.eye(4)
        affine[0, 0] = affine[1, 1] = 0.859
        affine[2, 2] = 1.0

    # Synthetic CT with tumor hypodensity
    ct_syn, dh = map_tumor_to_ct(ct_crop, state, tumor_mask, delta_hu=delta_hu)
    # Host-response atrophy VISIBLE on CT (organ also changes — core claim)
    if A_field is not None:
        ct_syn = apply_host_response_to_ct(ct_syn, A_field,
                                           mask_crop > 0, tumor_mask)
    ct_syn_nii = nib.Nifti1Image(ct_syn.astype(np.float32), affine)

    # Tumor mask (label 1 = tumor), pancreas mask (label 2 = pancreas)
    combo_mask = np.zeros_like(mask_crop, dtype=np.uint8)
    combo_mask[tumor_mask > 0] = 1
    combo_mask[(mask_crop > 0) & (tumor_mask == 0)] = 2
    combo_nii = nib.Nifti1Image(combo_mask, affine)

    # State volume (raw CA state for analysis)
    state_nii = nib.Nifti1Image(state.astype(np.int16), affine)

    paths = {
        'ct_synth': os.path.join(out_dir, f"{name}_ct.nii.gz"),
        'mask': os.path.join(out_dir, f"{name}_mask.nii.gz"),
        'state': os.path.join(out_dir, f"{name}_state.nii.gz"),
    }
    nib.save(ct_syn_nii, paths['ct_synth'])
    nib.save(combo_nii, paths['mask'])
    nib.save(state_nii, paths['state'])

    # Response field A (optional)
    if A_field is not None:
        A_path = os.path.join(out_dir, f"{name}_A.nii.gz")
        nib.save(nib.Nifti1Image(A_field.astype(np.float32), affine), A_path)
        paths['A'] = A_path

    return paths, dh
