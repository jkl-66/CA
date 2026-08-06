"""Comparison experiment matrix: original-style vs fixed interaction CA.
Records per-seed metrics: tumor/alive/necrotic, connectivity, eq_diam, A field.
"""
import os, sys, json
import numpy as np
import torch
import SimpleITK as sitk
from scipy.ndimage import label as ndlabel
from sklearn.decomposition import PCA

os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';'
    + os.environ.get('PATH', ''))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
from cellular.interaction_ca import allocate_tensors, update_interaction
from pdac_anatomy import sample_pdac_seed, build_pdac_resistance
from utils import compute_anatomy_field

DATA_DIR = "G:/JHU_CA"
OUT = "D:/code/JHU_CA/output_interaction_v2/experiments"
os.makedirs(OUT, exist_ok=True)
SEEDS = [42, 7, 123, 2024, 777]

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
res_np, exc_np = build_pdac_resistance(ct_crop, sel, anatomy == 1, anatomy == 2)

def run_ca(seed, steps, p_death, occ_thr):
    tensors = allocate_tensors(ct_crop.shape)
    tensors['state'].zero_()
    tensors['resistance'].copy_(torch.from_numpy(res_np))
    tensors['excluded'].copy_(torch.from_numpy(exc_np))
    tensors['pressure'].zero_()
    rng = np.random.default_rng(seed)
    sp = np.array(sample_pdac_seed(sel, anatomy == 1, rng=rng))
    tensors['state'][sp[0], sp[1], sp[2]] = 5
    for step in range(steps + 1):
        update_interaction(tensors['state'], tensors['resistance'], tensors['excluded'],
                           tensors['pressure'], 10, 0, 160, 0.5, 0.3, 1.0, 0.5,
                           p_death, occ_thr, seed, step)
    return tensors['state'].cpu().numpy()

def metrics(s):
    alive = (s >= 10) & (s < 160)
    dead = s == -1
    growing = (s >= 5) & (s < 10)
    n_alive, n_dead = alive.sum(), dead.sum()
    ratio = n_dead / max(n_alive + n_dead, 1) * 100
    lbl_arr, nf = ndlabel(alive.astype(np.uint8))
    sizes = [(lbl_arr == i).sum() for i in range(1, nf + 1)] if nf else [0]
    max_pct = max(sizes) / max(n_alive, 1) * 100 if n_alive else 0
    vol = n_alive * 0.859**3
    d_eq = 2 * (3 * vol / (4 * np.pi)) ** (1 / 3)
    tz, ty, tx = np.where(alive)
    elong = PCA(n_components=3).fit(np.stack([tz, ty, tx], axis=1)).explained_variance_[0] \
        / PCA(n_components=3).fit(np.stack([tz, ty, tx], axis=1)).explained_variance_[-1] if len(tz) > 3 else 1.0
    return dict(alive=n_alive, dead=n_dead, necrotic_ratio=ratio, growing=growing.sum(),
                components=nf, max_comp_pct=max_pct, eq_diam_mm=round(d_eq, 1), elongation=round(elong, 2))

print("=== Experiment matrix (5 seeds) ===")
print("A) original-style (p_death=0.1, occ_thr=18)  B) fixed (p_death=0.01, occ_thr=24)")
results = {"configs": {}, "meta": {"case": "PANCREAS_0001", "steps": 200,
           "spacing_mm": 0.859, "crop": [int(z1-z0), int(y1-y0), int(x1-x0)]}}
for cfg, (pd, ot) in {"A_original": (0.10, 18), "B_fixed": (0.01, 24)}.items():
    results["configs"][cfg] = {"p_death": pd, "occupied_threshold": ot, "seeds": {}}
    for seed in SEEDS:
        s = run_ca(seed, 200, pd, ot)
        m = metrics(s)
        results["configs"][cfg]["seeds"][str(seed)] = m
        print(f"  {cfg} seed={seed}: alive={m['alive']}, dead={m['dead']}, "
              f"necrotic={m['necrotic_ratio']:.1f}%, d={m['eq_diam_mm']}mm, elong={m['elongation']}")

with open(os.path.join(OUT, "experiments.json"), "w") as f:
    json.dump(results, f, indent=2, default=str)
print(f"\nSaved: {OUT}/experiments.json")
