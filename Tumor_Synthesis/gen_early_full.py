"""步骤5：完整早期表型生成（确诊前 1-3 年）—— 整合全部征象。

征象（文献对应）：
  1. 小肿瘤 T1（<2cm），近等密度/淡强化（Toshima: faint enhancement 26.2%）
  2. 上游局灶实质萎缩（Gonda 2024: FPA 26.6%, 最早征象 2.7 年）
  3. 上游 MPD 扩张（Gonda: MPD dilation 11.3%, ~1.1 年）
  4. 无突破（早期 T1 期，肿瘤局限胰腺内）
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
from utils import compute_anatomy_field
from mpd_dilation import dilate_upstream_duct
from phenotypes import sample_phenotype, PHENOTYPES
from sklearn.decomposition import PCA

DATA_DIR = 'G:/JHU_CA'
OUT = 'D:/code/JHU_CA/output_early_full'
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
anatomy = compute_anatomy_field(ct_crop, mask_crop, sel, 20, 100, 160)
duct_mask = anatomy == 1

# TCIA: head at HIGH x end → upstream = toward low x (tail) = -v
pan = np.argwhere(sel)
v = PCA(n_components=3).fit(pan).components_[0]
upstream_dir = -v

# 胰头种子（高轴端，对应 60% head 流行病学）
proj = pan @ v
head_pool = pan[proj > np.percentile(proj, 80)]

results = []
for seed in [42, 7, 123, 2024, 777]:
    for _ in range(3):  # 每个 seed 3 个表型样本
        # 从表型分布采样（E0-E4，审查意见 3：不再固定组合）
        phen = sample_phenotype(np.random.default_rng(seed * 100 + len(results)))
        cfg = PHENOTYPES[phen]
        steps = cfg['steps']
        atr_scale = cfg['atr_scale']
        duct_scale = cfg['duct_scale']
        # 胰头种子（同位置保证可比，head_at_low_axis=False 对齐 TCIA 解剖）
        sp = head_pool[len(head_pool)//2] if seed == 42 else head_pool[int(np.random.default_rng(seed).integers(0, len(head_pool)))]
        R.BASE_PARAMS['death_steps'] = 2  # 早期坏死极少（文献: 坏死少见）
        res = run_bidirectional(ct_crop, mask_crop, sel, steps=steps,
                                bidirectional=True, seed=seed,
                                head_at_low_axis=False, seed_override=sp,
                                early_mode=True)  # 无突破（T1）
        s = res['state']
        A = res['host'].A
        tumor, _ = smooth_tumor_mask(s, threshold=10, sigma=0.8)
        tumor[~sel] = 0  # 早期不突破
        n = int(tumor.sum())
        d = 2 * (3 * n * 0.859**3 / (4 * np.pi))**(1/3) if n else 0
        # 温和 ΔHU（近等密度/淡强化）
        ct_tumor, dh = map_tumor_to_ct(ct_crop, s, tumor, delta_hu=None, early=True)
        # 表型驱动的萎缩外观响应（强度 = atr_scale，病例内统计）
        atrophy = (A < 0.95) & sel & (tumor == 0)
        if atrophy.any() and atr_scale > 0:
            loss = np.clip(1.0 - A[atrophy], 0, 1)
            # 病例内：胰腺中位数 vs 胰周脂肪中位数
            from region_response import compute_region_stats
            st = compute_region_stats(ct_crop, sel)
            d_fat = st['fat_median'] - st['pancreas_median']
            ct_tumor[atrophy] += (atr_scale * d_fat * loss).astype(np.float32)
        # 表型驱动的 MPD 扩张（强度 = duct_scale）
        dilated = np.zeros_like(sel)
        mstat = dict(dilated=0)
        if duct_scale > 0:
            dilate_iter = 2 if duct_scale >= 0.8 else 1
            ct_final, dilated, mstat = dilate_upstream_duct(
                ct_tumor, duct_mask, tumor, upstream_dir, sel,
                dilate_iter=dilate_iter, fluid_hu=None)  # fluid_hu=None → 病例内
            ct_tumor = ct_final
        ct_final = ct_tumor
        # 保存
        d_ = os.path.join(OUT, f'{phen}_seed{seed}_{results.count([r for r in results if r["seed"]==seed])}')
        os.makedirs(d_, exist_ok=True)
        nib.save(nib.Nifti1Image(s.astype(np.int16), AFFINE), os.path.join(d_, 'state.nii.gz'))
        nib.save(nib.Nifti1Image(tumor.astype(np.uint8), AFFINE), os.path.join(d_, 'tumor.nii.gz'))
        nib.save(nib.Nifti1Image(ct_final.astype(np.float32), AFFINE), os.path.join(d_, 'ct.nii.gz'))
        nib.save(nib.Nifti1Image(A.astype(np.float32), AFFINE), os.path.join(d_, 'A.nii.gz'))
        nib.save(nib.Nifti1Image((dilated*1).astype(np.uint8), AFFINE), os.path.join(d_, 'dilated_duct.nii.gz'))
        atr_n = int(atrophy.sum())
        results.append(dict(phenotype=phen, seed=seed, steps=steps,
                            tumor_vox=n, eq_diam_mm=round(d,1),
                            delta_hu=round(float(dh),1),
                            atrophy_vox=atr_n,
                            dilated_duct_vox=int(mstat['dilated'])))
        print(f"seed={seed} {phen}: tumor={n}vox d={d:.1f}mm ΔHU={dh:.1f} "
              f"萎缩={atr_n} 胰管扩张={mstat['dilated']}")

with open(os.path.join(OUT, 'early_full_stats.json'), 'w') as f:
    json.dump(results, f, indent=1)
print(f"\n输出: {OUT}/  (共 {len(results)} 组)")
