"""体素级验证：合成 CT 是否真的修改了肿瘤/萎缩/胰管区域的体素值。

核心问题（用户质疑）："肿瘤对环境的影响是真的被画出来了，还是只是绘制了一个 mask？"
验证方法：对每个样本计算 diff = ct_syn - ct_orig（逐体素 HU 差），
分别统计肿瘤区、萎缩区、胰管扩张区的 diff 分布。若这些区域 diff 显著非零
且方向正确（肿瘤低密度、萎缩向脂肪、胰管液体化），则 CT 体素真实被修改，
不是 mask 叠加。
"""
import os
import numpy as np
import nibabel as nib
import SimpleITK as sitk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
_font = None
for fn in ['SimHei', 'Microsoft YaHei', 'Noto Sans SC']:
    try:
        font_manager.findfont(fn, fallback_to_default=False); _font = fn; break
    except Exception:
        pass
if _font:
    matplotlib.rcParams['font.sans-serif'] = [_font, 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

DATA_DIR = 'G:/JHU_CA'
EARLY = 'D:/code/JHU_CA/output_early_full'

# 原始 CT
ct = sitk.ReadImage(f'{DATA_DIR}/nifti/PANCREAS_0001.nii.gz')
lbl = sitk.ReadImage(f'{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz')
img = sitk.GetArrayFromImage(ct).astype(np.float32)
mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]
zs, ys, xs = np.where(mask > 0)
z0,z1 = max(zs.min()-5,0), min(zs.max()+6, img.shape[0])
y0,y1 = max(ys.min()-5,0), min(ys.max()+6, img.shape[1])
x0,x1 = max(xs.min()-5,0), min(xs.max()+6, img.shape[2])
ct_orig = img[z0:z1, y0:y1, x0:x1].copy()
sel = mask[z0:z1, y0:y1, x0:x1] > 0

print("=== 体素级 CT 修改验证（合成 vs 原始）===")
print(f"{'样本':<18}{'肿瘤ΔHU':<10}{'萎缩ΔHU':<10}{'胰管ΔHU':<10}{'胰腺外ΔHU':<10}{'未修改区Δ':<10}")
print(f"{'':<18}{'(应<0)':<10}{'(应向脂肪)':<10}{'(应液体化)':<10}{'(应≈0)':<10}{'(应≈0)':<10}")

results = []
for seed in [42, 7]:
    for steps in [60, 100]:
        d = os.path.join(EARLY, f'early_S{steps}_seed{seed}')
        if not os.path.exists(os.path.join(d, 'ct.nii.gz')): continue
        ct_syn = nib.load(os.path.join(d, 'ct.nii.gz')).get_fdata().astype(np.float32)
        tumor = nib.load(os.path.join(d, 'tumor.nii.gz')).get_fdata().astype(bool)
        A = nib.load(os.path.join(d, 'A.nii.gz')).get_fdata()
        dilated = nib.load(os.path.join(d, 'dilated_duct.nii.gz')).get_fdata().astype(bool)
        diff = ct_syn - ct_orig
        # 分区
        atr = (A < 0.95) & sel & (tumor == 0)
        # 萎缩区去掉胰管扩张区（避免混淆）
        atr_only = atr & ~dilated
        dil_only = dilated & sel
        out_pan = ~sel & (ct_orig > -200)  # 胰腺外组织
        unchanged = sel & (tumor == 0) & (A > 0.99)  # 未被修改的胰腺
        def stat(m):
            if m.sum() < 5: return float('nan')
            return float(np.mean(diff[m]))
        d_t = stat(tumor); d_a = stat(atr_only); d_d = stat(dil_only)
        d_o = stat(out_pan); d_u = stat(unchanged)
        results.append(dict(seed=seed, steps=steps, tumor_dhu=d_t, atr_dhu=d_a,
                            duct_dhu=d_d, outside_dhu=d_o, unchanged_dhu=d_u))
        print(f"seed{seed}_S{steps:<9}{d_t:<10.1f}{d_a:<10.1f}{d_d:<10.1f}{d_o:<10.2f}{d_u:<10.3f}")

print("\n验证判据：")
print("  肿瘤区 ΔHU < 0（低密度） 萎缩区 ΔHU < -10（向脂肪） 胰管区 ΔHU < 0（液体）")
print("  胰腺外 ΔHU ≈ 0（未误改） 未修改区 ΔHU ≈ 0（背景未动）")
