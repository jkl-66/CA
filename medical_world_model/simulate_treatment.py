"""MeWM-style treatment simulation: run CA with different treatment protocols."""
import sys, os, time, random, copy
import numpy as np
import torch

# Fix DLL path
os.environ['PATH'] = (
    r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';'
    + os.environ.get('PATH', '')
)

import SimpleITK as sitk

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tumor_Synthesis"))
from cellular.interaction_ca import (
    update_interaction, build_resistance_field, allocate_tensors, _HAS_CUDA
)
from utils import compute_anatomy_field
from treatment_protocols import TREATMENTS, get_treatment_params, BASELINE_PARAMS

DATA_DIR = "G:/JHU_CA"
OUT_DIR  = "D:/code/JHU_CA/medical_world_model/output"
os.makedirs(OUT_DIR, exist_ok=True)

# ===== Load data once =====
ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
img = sitk.GetArrayFromImage(ct).astype(np.float32)
mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]

zs, ys, xs = np.where(mask > 0)
z0, z1 = max(zs.min()-5,0), min(zs.max()+6, img.shape[0])
y0, y1 = max(ys.min()-5,0), min(ys.max()+6, img.shape[1])
x0, x1 = max(xs.min()-5,0), min(xs.max()+6, img.shape[2])
CT_CROP = img[z0:z1, y0:y1, x0:x1].copy()
MASK_CROP = mask[z0:z1, y0:y1, x0:x1]
SELECT_ORGAN = (MASK_CROP > 0)

# Pre-compute fields (same for all treatments)
ANATOMY = compute_anatomy_field(CT_CROP, MASK_CROP, SELECT_ORGAN, 20, 100, 160)
DUCT_MASK = ANATOMY == 1
VESSEL_MASK = ANATOMY == 2
RESISTANCE_NP, EXCLUDED_NP = build_resistance_field(
    CT_CROP, SELECT_ORGAN, DUCT_MASK, VESSEL_MASK)

print(f"Pancreas crop: {CT_CROP.shape}")
print(f"Fields: duct={DUCT_MASK.sum()}vox, vessel={VESSEL_MASK.sum()}vox")


def run_treatment(treatment_name, seed=42, steps=200):
    """Run CA under a given treatment protocol.
    
    Returns dict with results.
    """
    params = get_treatment_params(treatment_name, steps)
    
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    
    # Allocate tensors
    tensors = allocate_tensors(CT_CROP.shape)
    tensors['state'].zero_()
    tensors['resistance'].copy_(torch.from_numpy(RESISTANCE_NP))
    tensors['excluded'].copy_(torch.from_numpy(EXCLUDED_NP))
    tensors['pressure'].zero_()
    
    # Seed at pancreas center
    sp = np.array([int(zs.mean()-z0), int(ys.mean()-y0), int(xs.mean()-x0)])
    tensors['state'][sp[0], sp[1], sp[2]] = 5
    
    # Run CA
    n_steps = params['n_steps']
    t0 = time.time()
    for step in range(n_steps + 1):
        update_interaction(
            tensors['state'], tensors['resistance'], tensors['excluded'],
            tensors['pressure'],
            threshold=params['threshold'],
            organ_standard_val=params['organ_standard_val'],
            outrange_standard_val=params['outrange_standard_val'],
            lambda_press=params['lambda_press'],
            lambda_inv=params['lambda_inv'],
            c_inv=params['c_inv'],
            T=params['T'],
            p_death=params['p_death'],
            occupied_threshold=params['occupied_threshold'],
            seed=seed, step=step,
        )
    elapsed = time.time() - t0
    
    state_np = tensors['state'].cpu().numpy()
    
    # Metrics
    tumor = ((state_np >= params['threshold']) & 
             (state_np < params['outrange_standard_val']))
    dead = (state_np == -1)
    growing = ((state_np >= params['threshold']//2) & 
               (state_np < params['threshold']))
    
    n_tumor = tumor.sum()
    n_dead = dead.sum()
    n_growing = growing.sum()
    
    vol_mm3 = n_tumor * 0.859**3
    eq_diam = 2 * (3 * vol_mm3 / (4 * np.pi)) ** (1/3)
    
    # Interaction metrics
    from scipy.ndimage import label
    lbl_arr, nf = label(tumor.astype(np.uint8))
    sizes = [(lbl_arr==i).sum() for i in range(1, nf+1)] if nf else [0]
    max_comp = max(sizes) / max(n_tumor, 1) * 100 if n_tumor else 0
    
    return {
        'treatment': treatment_name,
        'label': TREATMENTS.get(treatment_name, {}).get('label', treatment_name),
        'state': state_np,
        'tumor': tumor,
        'n_tumor': n_tumor,
        'n_dead': n_dead,
        'n_growing': n_growing,
        'eq_diam_mm': eq_diam,
        'n_components': nf,
        'max_component_pct': max_comp,
        'dead_fraction': n_dead / max(n_tumor, 1),
        'params': params,
        'elapsed': elapsed,
    }


def print_comparison(results):
    """Print a comparison table of treatment outcomes."""
    print(f"\n{'='*65}")
    print(f"{'Treatment':<25} {'Tumor(vox)':<12} {'Dead':<8} {'Diam(mm)':<10} {'Comp':<6} {'Time':<6}")
    print(f"{'='*65}")
    for name, res in results.items():
        print(f"{res['label']:<25} {res['n_tumor']:<12} {res['n_dead']:<8} "
              f"{res['eq_diam_mm']:<10.1f} {res['n_components']:<6} {res['elapsed']:<6.1f}")
    print(f"{'='*65}")
    
    # Compare with no_treatment
    if 'no_treatment' in results:
        base = results['no_treatment']
        print(f"\nEfficacy vs Control:")
        for name, res in results.items():
            if name == 'no_treatment': continue
            vol_reduction = (1 - res['n_tumor']/max(base['n_tumor'], 1)) * 100
            dead_ratio = res['dead_fraction'] / max(base['dead_fraction'], 0.001)
            print(f"  {res['label']:<20}: volume -{vol_reduction:.0f}%  "
                  f"dead {dead_ratio:.1f}x vs control")
