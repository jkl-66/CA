"""步骤1：早期小肿瘤生成（50-80 步）+ 温和 ΔHU（近等密度）。

目标：确诊前 1-3 年表型 —— 小肿瘤（<2cm, T1 期），CT 上近等密度/淡强化。
"""
import os, sys, json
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
from export_3d import smooth_tumor_mask, map_tumor_to_ct
from scipy.ndimage import label as ndlabel

DATA_DIR = 'G:/JHU_CA'
OUT = 'D:/code/JHU_CA/output_early_v2'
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

# 早期：小步数 + 温和 ΔHU（近等密度，Toshima "faint enhancement"）
results = []
for seed in [42, 7, 123, 2024, 777]:
    for steps in [40, 60, 80]:
        R.BASE_PARAMS['death_steps'] = 2  # 早期坏死极少
        res = run_bidirectional(ct_crop, mask_crop, sel, steps=steps,
                                bidirectional=True, seed=seed)
        s = res['state']
        tumor, _ = smooth_tumor_mask(s, threshold=10, sigma=0.8)
        tumor[~sel] = 0  # 早期不突破
        n = int(tumor.sum())
        d = 2 * (3 * n * 0.859**3 / (4 * np.pi))**(1/3) if n else 0
        # 温和 ΔHU：近等密度（Toshima: faint enhancement 26.2%）
        ct_syn, dh = map_tumor_to_ct(ct_crop, s, tumor, delta_hu=None, early=True)
        # 保存
        d_ = os.path.join(OUT, f'early_S{steps}_seed{seed}')
        os.makedirs(d_, exist_ok=True)
        nib.save(nib.Nifti1Image(s.astype(np.int16), AFFINE), os.path.join(d_, 'state.nii.gz'))
        nib.save(nib.Nifti1Image(tumor.astype(np.uint8), AFFINE), os.path.join(d_, 'tumor.nii.gz'))
        nib.save(nib.Nifti1Image(ct_syn.astype(np.float32), AFFINE), os.path.join(d_, 'ct.nii.gz'))
        results.append(dict(seed=seed, steps=steps, tumor_vox=n, eq_diam_mm=round(d,1),
                            delta_hu=round(float(dh),1)))
        print(f"seed={seed} S{steps}: tumor={n}vox d={d:.1f}mm ΔHU={dh:.1f}")

# 统计
print("\n=== 早期表型统计 ===")
for steps in [40, 60, 80]:
    sub = [r for r in results if r['steps'] == steps]
    d = np.mean([r['eq_diam_mm'] for r in sub])
    hu = np.mean([r['delta_hu'] for r in sub])
    print(f"S{steps}: 平均直径={d:.1f}mm, 平均ΔHU={hu:.1f} (近等密度: |ΔHU|<10 为等密度)")

with open(os.path.join(OUT, 'early_stats.json'), 'w') as f:
    json.dump(results, f, indent=1)
print(f"\n输出: {OUT}/")
