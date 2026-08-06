"""Generate 5 PDAC tumors: save 3D NIfTI (mask/CT/A) + smoothed PNG visualization."""
import os, sys
import numpy as np
import torch
import SimpleITK as sitk
from scipy.ndimage import label as ndlabel, distance_transform_edt
from sklearn.decomposition import PCA

os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';'
    + os.environ.get('PATH', ''))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
from run_interaction_v2 import run_bidirectional
from utils import compute_anatomy_field
from pdac_anatomy import _pancreas_axis_coord
from export_3d import smooth_tumor_mask, save_3d_outputs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
_font = None
for fn in ['SimHei', 'Microsoft YaHei', 'Noto Sans SC']:
    try:
        font_manager.findfont(fn, fallback_to_default=False); _font = fn; break
    except: pass
if _font: matplotlib.rcParams['font.sans-serif'] = [_font, 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

DATA_DIR = "G:/JHU_CA"
OUT = "D:/code/JHU_CA/output_interaction_v2"
os.makedirs(OUT, exist_ok=True)
ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
img = sitk.GetArrayFromImage(ct).astype(np.float32)
mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]
zs, ys, xs = np.where(mask > 0)
z0, z1 = max(zs.min()-5,0), min(zs.max()+6, img.shape[0])
y0, y1 = max(ys.min()-5,0), min(ys.max()+6, img.shape[1])
x0, x1 = max(xs.min()-5,0), min(xs.max()+6, img.shape[2])
ct_crop = img[z0:z1, y0:y1, x0:x1].copy()
mask_crop = mask[z0:z1, y0:y1, x0:x1]
sel = (mask_crop > 0)
anatomy = compute_anatomy_field(ct_crop, mask_crop, sel, 20, 100, 160)
duct = anatomy == 1
coord = _pancreas_axis_coord(sel)

print("=== 5x PDAC generation (3D NIfTI + smoothed PNG) ===")
for seed in [42, 7, 123, 2024, 777]:
    res = run_bidirectional(ct_crop, mask_crop, sel, steps=120, bidirectional=True, seed=seed)
    s = res['state']
    # Smoothed tumor mask (removes voxel-blockiness)
    tumor_smooth, soft = smooth_tumor_mask(s, threshold=10, sigma=0.8)
    tumor_smooth[~sel] = 0  # keep inside pancreas
    n = tumor_smooth.sum()
    tz, ty, tx = np.where(tumor_smooth)
    ev = PCA(n_components=3).fit(np.stack([tz,ty,tx],axis=1)).explained_variance_
    elong = ev[0]/ev[2]
    lbl_arr, nf = ndlabel(tumor_smooth.astype(np.uint8))
    sizes = [(lbl_arr==i).sum() for i in range(1,nf+1)] if nf else [0]
    vol = n * 0.859**3
    d_eq = 2*(3*vol/(4*np.pi))**(1/3)
    A = res['host'].A if res['host'] else None
    atr = (A < 0.8).sum() if A is not None else 0
    # in/out ratio from raw state
    tumor_raw = (s >= 10) & (s < 160)
    ins = (tumor_raw & sel).sum(); out = (tumor_raw & ~sel).sum()
    in_pct = ins / max(tumor_raw.sum(), 1) * 100

    # Save 3D NIfTI (mask/CT/A/state) — CT includes host-response atrophy
    paths, dh = save_3d_outputs(OUT, f"pdac_{seed}", ct_crop, mask_crop, s,
                                tumor_smooth, A_field=A, delta_hu=None)
    print(f"seed={seed}: tumor={n}vox d={d_eq:.0f}mm elong={elong:.2f} "
          f"in-pancreas={in_pct:.0f}% atrophy={atr}vox ΔHU={dh:.0f} | 3D saved")

    # Smoothed PNG (3 panels): CT, overlay, A field
    best_z = int(np.median(tz))
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ax[0].imshow(ct_crop[best_z], cmap='gray', origin='lower', vmin=-100, vmax=300)
    ax[0].set_title(f'CT z={best_z}', fontsize=12); ax[0].axis('off')
    p_slc=(mask_crop[best_z]>0); t_slc=tumor_smooth[best_z]>0
    ov=np.zeros((*ct_crop[best_z].shape,3),dtype=np.float32)
    g=np.clip((ct_crop[best_z]+150)/450,0,1)
    ov[...,0]=ov[...,1]=ov[...,2]=g
    ov[p_slc&~t_slc,1]=0.45; ov[p_slc&~t_slc,0]=0.15
    ov[t_slc,0]=0.95; ov[t_slc,1]=0.05
    ax[1].imshow(ov, origin='lower'); ax[1].set_title('pancreas(green)+tumor(red)', fontsize=12); ax[1].axis('off')
    if A is not None:
        im = ax[2].imshow(A[best_z], cmap='YlOrRd', origin='lower', vmin=0, vmax=1)
        ax[2].set_title(f'response field A (atrophy {atr}vox)', fontsize=12)
        plt.colorbar(im, ax=ax[2], fraction=0.046)
    ax[2].axis('off')
    plt.suptitle(f'PDAC seed={seed} | {n}vox d={d_eq:.0f}mm elong={elong:.2f} ΔHU={dh:.0f}', fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0,0,1,0.94])
    plt.savefig(f'{OUT}/pdac_{seed}.png', dpi=160, bbox_inches='tight')
    plt.close()
print(f"\nAll saved to {OUT}/ : NIfTI (pdac_<seed>_mask/ct/state/A.nii.gz) + PNG")
