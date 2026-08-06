"""Interaction-Field CA: complete run script on TCIA pancreas data."""
import sys, os, time, random

# Fix DLL path for CUDA
import torch
os.environ['PATH'] = (
    r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';'
    + os.environ.get('PATH', '')
)

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

_font = None
for fn in ['SimHei', 'Microsoft YaHei', 'Noto Sans SC']:
    try:
        font_manager.findfont(fn, fallback_to_default=False)
        _font = fn; break
    except: continue
if _font: matplotlib.rcParams['font.sans-serif'] = [_font, 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
from cellular.interaction_ca import (
    update_interaction, build_resistance_field, allocate_tensors, _HAS_CUDA
)
from utils import compute_anatomy_field

DATA_DIR = "G:/JHU_CA"
OUT_DIR  = "D:/code/JHU_CA/output_interaction_v1"

PARAMS = {
    'threshold': 10,
    'organ_standard_val': 0,
    'outrange_standard_val': 160,
    'lambda_press': 0.5,
    'lambda_inv': 0.3,
    'c_inv': 1.0,
    'T': 0.5,
    'p_death': 0.01,
    'occupied_threshold': 24,
    'R_out': 0.3,
    'R_duct_wall': 0.8,
    'R_vessel_wall': 0.8,
    'n_steps': 200,
}

def grow_interaction(cropped_ct, cropped_mask, select_organ, params, seed_val=42):
    """Run Interaction-Field CA."""
    p = params
    random.seed(seed_val); np.random.seed(seed_val); torch.manual_seed(seed_val)
    
    # Build anatomy field for duct/vessel
    anatomy = compute_anatomy_field(cropped_ct, cropped_mask, select_organ, 20, 100, 160)
    duct_mask = anatomy == 1
    vessel_mask = anatomy == 2
    
    # Build resistance field
    resistance_np, excluded_np = build_resistance_field(
        cropped_ct, select_organ, duct_mask, vessel_mask,
        R_out=p['R_out'], R_duct_wall=p['R_duct_wall'], R_vessel_wall=p['R_vessel_wall'])
    
    # Allocate CUDA tensors
    tensors = allocate_tensors(cropped_ct.shape, device='cuda')
    tensors['state'].zero_()
    tensors['resistance'].copy_(torch.from_numpy(resistance_np))
    tensors['excluded'].copy_(torch.from_numpy(excluded_np))
    tensors['pressure'].zero_()
    
    D, H, W = cropped_ct.shape
    HPW = H * W
    
    # Seed: single cell at center of pancreas
    # Use anatomy field to find duct, or fallback to pancreas center
    duct_coords = np.argwhere(duct_mask & select_organ)
    if duct_coords.size > 0:
        sp = duct_coords[np.random.choice(len(duct_coords))]
    else:
        zs, ys, xs = np.where(select_organ)
        sp = np.array([zs.mean(), ys.mean(), xs.mean()], dtype=int)
    
    sp_idx = sp[0] * HPW + sp[1] * W + sp[2]
    tensors['state'].view(-1)[sp_idx] = p['threshold'] // 2
    
    # Run CA
    for step in range(p['n_steps'] + 1):
        update_interaction(
            tensors['state'], tensors['resistance'], tensors['excluded'],
            tensors['pressure'],
            threshold=p['threshold'], organ_standard_val=p['organ_standard_val'],
            outrange_standard_val=p['outrange_standard_val'],
            lambda_press=p['lambda_press'], lambda_inv=p['lambda_inv'],
            c_inv=p['c_inv'], T=p['T'], p_death=p['p_death'],
            occupied_threshold=p['occupied_threshold'], seed=42, step=step,
        )
    
    # Extract result
    state_np = tensors['state'].cpu().numpy()
    tumor = ((state_np >= p['threshold'] // 2) & 
             (state_np < p['outrange_standard_val'])).astype(np.uint8)
    
    # Blur (same as original P2C post-processing)
    import cv2
    tumor_float = tumor.astype(np.float32)
    for z in range(tumor.shape[0]):
        tumor_float[z] = cv2.GaussianBlur(tumor_float[z], (3, 3), 0)
    tumor = (tumor_float > 0.5).astype(np.uint8)
    
    # Enforce organ constraint
    tumor[~select_organ] = 0
    
    return state_np, tumor, tensors


def compute_eq_diam(n_vox, spacing=0.859):
    vol = n_vox * spacing**3
    return 2 * (3 * vol / (4 * np.pi)) ** (1/3)


def visualize(ct_orig, mask_orig, state_np, params, title, out_path):
    """3-panel: CT | pancreas+mask overlay | tumor state heatmap (corrected)"""
    threshold = params['threshold']
    tumor = ((state_np >= threshold) & (state_np < params['outrange_standard_val'])).astype(np.uint8)
    tumor_visible = ((state_np >= threshold // 2) & (state_np < params['outrange_standard_val'])).astype(np.uint8)
    
    zs = np.argwhere(tumor)
    if len(zs) == 0: return
    best_z = int(np.median(zs[:, 0]))
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Panel 1: Original CT
    axes[0].imshow(ct_orig[best_z], cmap='gray', origin='lower', vmin=-100, vmax=300)
    axes[0].set_title(f'原始 CT (z={best_z})', fontsize=13)
    axes[0].axis('off')
    
    # Panel 2: Pancreas(green) + Tumor(red) overlay
    p_slc = (mask_orig[best_z] > 0)
    t_slc = tumor[best_z].astype(bool)  # Only mature cells as solid tumor
    ov = np.zeros((*ct_orig[best_z].shape, 3), dtype=np.float32)
    g = np.clip((ct_orig[best_z] + 150) / 450, 0, 1)
    ov[..., 0] = ov[..., 1] = ov[..., 2] = g
    ov[p_slc & ~t_slc, 1] = 0.45   # pancreas green
    ov[p_slc & ~t_slc, 0] = 0.15
    ov[t_slc, 0] = 0.95           # tumor red
    ov[t_slc, 1] = 0.05
    # Also show proliferating cells (state 5-9) as faint red
    prolif = (tumor_visible[best_z] & ~t_slc)
    ov[prolif, 0] = 0.6
    ov[prolif, 1] = 0.2
    axes[1].imshow(ov, origin='lower')
    axes[1].set_title(f'胰腺(绿)+肿瘤(红) 淡红=增殖', fontsize=13)
    axes[1].axis('off')
    
    # Panel 3: State heatmap (normalized to [0,1])
    s_slice = state_np[best_z].astype(np.float32)
    s_slice = np.clip(s_slice / params['threshold'], 0, 1)  # 0→0, 5→0.5, 10→1.0
    s_slice[mask_orig[best_z] == 0] = 0  # mask out non-pancreas
    im = axes[2].imshow(s_slice, cmap='inferno', origin='lower', vmin=0, vmax=1)
    axes[2].set_title(f'肿瘤 state (0~10→0~1)\n{int((tumor).sum())}vox 成熟', fontsize=13)
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046)
    
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    
    ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
    lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
    img = sitk.GetArrayFromImage(ct).astype(np.float32)
    mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
    if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]
    
    # Crop to pancreas
    zs, ys, xs = np.where(mask > 0)
    z0, z1 = max(zs.min()-5,0), min(zs.max()+6, img.shape[0])
    y0, y1 = max(ys.min()-5,0), min(ys.max()+6, img.shape[1])
    x0, x1 = max(xs.min()-5,0), min(xs.max()+6, img.shape[2])
    ct_crop = img[z0:z1, y0:y1, x0:x1].copy()
    mask_crop = mask[z0:z1, y0:y1, x0:x1]
    select_organ = (mask_crop > 0)
    
    print(f"Pancreas crop: {ct_crop.shape}")
    
    state_np, tumor, tensors = grow_interaction(ct_crop, mask_crop, select_organ, PARAMS)
    n_vox = tumor.sum()
    d_eq = compute_eq_diam(n_vox)
    print(f"Tumor: {n_vox}vox, eq_diam={d_eq:.1f}mm")
    
    vis_path = os.path.join(OUT_DIR, "interaction_v1.png")
    visualize(ct_crop, mask_crop, state_np, PARAMS,
              f"Interaction-Field CA | {n_vox}vox d={d_eq:.0f}mm | steps={PARAMS['n_steps']}",
              vis_path)
    print(f"Saved: {vis_path}")


if __name__ == "__main__":
    if not _HAS_CUDA:
        print("ERROR: Interaction CUDA kernel not compiled.")
        print("Run: cd Tumor_Synthesis/cellular && python setup.py build_ext --inplace")
    else:
        main()
