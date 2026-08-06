"""Duct-anisotropic resistance test: automatic direction from duct geometry."""
import os, sys
import numpy as np
import torch
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA

os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';'
    + os.environ.get('PATH', ''))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
from cellular.interaction_ca import allocate_tensors, update_interaction, build_resistance_field
from utils import compute_anatomy_field
from pdac_anatomy import sample_pdac_seed

DATA_DIR = "G:/JHU_CA"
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


def build_anisotropic_resistance(ct, sel, duct, radius=4.0, amp=0.25):
    """Low resistance along duct axis, normal perpendicular.
    Direction derived automatically from local duct geometry (no labeling)."""
    res, exc = build_resistance_field(ct, sel, duct, anatomy == 2, R_out=0.3)
    res = res.copy()
    if not duct.any():
        return res, exc
    dcoords = np.argwhere(duct).astype(np.float64)
    duct_tree = cKDTree(dcoords)
    pan_coords = np.argwhere(sel).astype(np.float64)
    dists, idx = duct_tree.query(pan_coords, k=1)
    # Precompute local tangent for each unique nearest duct voxel
    tang = {}
    for di in np.unique(idx):
        nb = duct_tree.query_ball_point(dcoords[di], r=radius)
        if len(nb) >= 3:
            tang[int(di)] = PCA(n_components=3).fit(dcoords[nb]).components_[0]
    for i, pc in enumerate(pan_coords):
        t = tang.get(int(idx[i]))
        if t is None:
            continue
        v = pc - dcoords[int(idx[i])]
        nrm = np.linalg.norm(v)
        if nrm < 1e-6:
            continue
        corr = abs(np.dot(v / nrm, t))
        zi, yi, xi = int(pc[0]), int(pc[1]), int(pc[2])
        res[zi, yi, xi] = np.clip(res[zi, yi, xi] - amp * corr, 0.1, 1.5)
    return res, exc


def run(seed, res, exc, steps=150):
    tensors = allocate_tensors(ct_crop.shape)
    tensors['state'].zero_()
    tensors['resistance'].copy_(torch.from_numpy(res))
    tensors['excluded'].copy_(torch.from_numpy(exc))
    tensors['pressure'].zero_()
    rng = np.random.default_rng(seed)
    sp = np.array(sample_pdac_seed(sel, duct, rng=rng))
    tensors['state'][sp[0], sp[1], sp[2]] = 5
    for step in range(steps + 1):
        update_interaction(tensors['state'], tensors['resistance'], tensors['excluded'],
                           tensors['pressure'], 10, 0, 160, 0.5, 0.3, 1.0, 0.5, 0.1, seed, step)
    return tensors['state'].cpu().numpy()


print("Building anisotropic resistance...")
res_a, exc_a = build_anisotropic_resistance(ct_crop, sel, duct)
duct_pca = PCA(n_components=3).fit(np.argwhere(duct))
print("=== tumor principal axis vs duct axis angle (deg) ===")
angs = []
for seed in [42, 7, 123, 2024, 777]:
    s = run(seed, res_a, exc_a)
    tumor = (s >= 10) & (s < 160)
    tz, ty, tx = np.where(tumor)
    t_axis = PCA(n_components=3).fit(np.stack([tz, ty, tx], axis=1)).components_[0]
    ang = np.degrees(np.arccos(np.clip(abs(np.dot(t_axis, duct_pca.components_[0])), -1, 1)))
    angs.append(ang)
    print(f"seed={seed}: tumor={tumor.sum()}vox angle={ang:.0f}deg")
print(f"mean angle: {np.mean(angs):.0f}deg  (越小越沿导管)")
