"""V2 消融实验：同一病例/seed/步数，逐项开关模块。

组合：
  orig      : 原版 Pixel2Cancer（已有 NIfTI）
  v2_grow   : V2 纯生长（无坏死、无宿主响应）
  v2_nec    : V2 + 坏死阶段（P2C 式, death_steps=8）
  v2_host   : V2 + 宿主响应 A（双向, 无坏死）
  v2_full   : V2 全开（宿主响应 + 坏死）
  v2_patient: V2 全开 + 高风险病患 condition
"""
import os, sys, json, random
import numpy as np
import torch
import SimpleITK as sitk
import nibabel as nib

os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';'
    + os.environ.get('PATH', ''))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
import run_interaction_v2 as R
from run_interaction_v2 import run_bidirectional
from scipy.ndimage import label as ndlabel
from sklearn.decomposition import PCA

DATA_DIR = 'G:/JHU_CA'
OUT = 'D:/code/JHU_CA/output_nifti/ablation'
os.makedirs(OUT, exist_ok=True)
AFFINE = np.eye(4); AFFINE[0,0]=AFFINE[1,1]=0.859; AFFINE[2,2]=1.0

ct = sitk.ReadImage(f'{DATA_DIR}/nifti/PANCREAS_0001.nii.gz')
lbl = sitk.ReadImage(f'{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz')
img = sitk.GetArrayFromImage(ct).astype(np.float32)
mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]
zs, ys, xs = np.where(mask > 0)
z0,z1 = max(zs.min()-5,0), min(zs.max()+6, img.shape[0])
y0,y1 = max(ys.min()-5,0), min(ys.max()+6, img.shape[1])
x0,x1 = max(xs.min()-5,0), min(xs.max()+6, img.shape[2])
ct_crop = img[z0:z1, y0:y1, x0:x1].copy()
mask_crop = mask[z0:z1, y0:y1, x0:x1]
sel = (mask_crop > 0)

def metrics(state):
    alive = (state >= 10) & (state < 160)
    nec = (state == -1)
    a, n = int(alive.sum()), int(nec.sum())
    total = a + n
    zyx = np.argwhere(alive)
    ev = PCA(n_components=3).fit(zyx).explained_variance_ if len(zyx) > 3 else np.array([1,1,1])
    lbl, nf = ndlabel(alive.astype(np.uint8))
    sizes = [(lbl==i).sum() for i in range(1, nf+1)] if nf else [0]
    inside_pancreas = (alive & sel).sum()
    return dict(alive=a, nec=n, nec_ratio=float(n/max(total,1)),
                comps=nf, largest_pct=float(max(sizes)/max(a,1)*100) if a else 0,
                pca=float(ev[0]/max(ev[2],1e-6)),
                in_pancreas=float(inside_pancreas/max(a,1)*100) if a else 0)

configs = [
    ('v2_grow',   dict(bidirectional=False, death_steps=0, patient=None)),
    ('v2_nec',    dict(bidirectional=False, death_steps=8, patient=None)),
    ('v2_host',   dict(bidirectional=True,  death_steps=0, patient=None)),
    ('v2_full',   dict(bidirectional=True,  death_steps=8, patient=None)),
    ('v2_patient',dict(bidirectional=True,  death_steps=8,
                       patient={'age':75,'sex':'M','smoker':True,'bmi':32,'diabetes':True})),
]
seed = 42; steps = 200
results = []
for name, cfg in configs:
    R.BASE_PARAMS['death_steps'] = cfg['death_steps']
    res = run_bidirectional(ct_crop, mask_crop, sel, steps=steps,
                            bidirectional=cfg['bidirectional'], seed=seed,
)
    state = res['state']
    m = metrics(state)
    m['name'] = name
    results.append(m)
    # save state nifti for inspection
    d = os.path.join(OUT, f'{name}_S{steps}_seed{seed}')
    os.makedirs(d, exist_ok=True)
    nib.save(nib.Nifti1Image(state.astype(np.int16), AFFINE), os.path.join(d, 'state.nii.gz'))
    print(f"{name}: alive={m['alive']}, nec={m['nec']}, nec_ratio={m['nec_ratio']:.2f}, "
          f"comps={m['comps']}, largest={m['largest_pct']:.0f}%, pca={m['pca']:.2f}, "
          f"in_pancreas={m['in_pancreas']:.0f}%")

# 原版结果（从 gradient 读取，crop 维度不同，单独处理）
gd = 'D:/code/JHU_CA/output_nifti/gradient/original_S200_seed42'
orig_state = nib.load(os.path.join(gd, 'state.nii.gz')).get_fdata()
def metrics_orig(state):
    alive = (state >= 10) & (state < 160)
    nec = (state == -1)
    a, n = int(alive.sum()), int(nec.sum())
    total = a + n
    zyx = np.argwhere(alive)
    ev = PCA(n_components=3).fit(zyx).explained_variance_ if len(zyx) > 3 else np.array([1,1,1])
    lbl, nf = ndlabel(alive.astype(np.uint8))
    sizes = [(lbl==i).sum() for i in range(1, nf+1)] if nf else [0]
    return dict(alive=a, nec=n, nec_ratio=float(n/max(total,1)),
                comps=nf, largest_pct=float(max(sizes)/max(a,1)*100) if a else 0,
                pca=float(ev[0]/max(ev[2],1e-6)), in_pancreas=None)
m = metrics_orig(orig_state); m['name'] = 'orig'
results.insert(0, m)
print(f"orig: alive={m['alive']}, nec={m['nec']}, nec_ratio={m['nec_ratio']:.2f}, "
      f"comps={m['comps']}, largest={m['largest_pct']:.0f}%, pca={m['pca']:.2f}")

with open(os.path.join(OUT, 'ablation_summary.json'), 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=1)
print('\nSaved ablation_summary.json')
