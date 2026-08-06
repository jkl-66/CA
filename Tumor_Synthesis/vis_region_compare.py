"""原版 vs region 对比图：肿瘤区一致 + 周边区域响应可见。"""
import os
import numpy as np, nibabel as nib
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

OUT = 'D:/code/JHU_CA/output_region_v2'
FIG = os.path.join(OUT, 'figures')
os.makedirs(FIG, exist_ok=True)
# 胰腺 bbox crop 坐标
import SimpleITK as sitk
mask = sitk.GetArrayFromImage(sitk.ReadImage('G:/JHU_CA/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz')).astype(np.int32)
org = np.where(np.isin(mask, [1,2]))
z0,z1 = np.min(org[0]),np.max(org[0]); y0,y1 = np.min(org[1]),np.max(org[1]); x0,x1 = np.min(org[2]),np.max(org[2])

# 无坏死样本（seed7 S80）展示更清晰
d = os.path.join(OUT, 'region_S80_seed7')
ct_orig = nib.load(os.path.join(d,'ct_original.nii.gz')).get_fdata()[z0:z1+1,y0:y1+1,x0:x1+1]
ct_region = nib.load(os.path.join(d,'ct.nii.gz')).get_fdata()[z0:z1+1,y0:y1+1,x0:x1+1]
labels = nib.load(os.path.join(d,'labels.nii.gz')).get_fdata()
state = nib.load(os.path.join(d,'state.nii.gz')).get_fdata()
tumor = (state >= 10) & (state < 160)
atr = labels == 3; dd = labels == 4; peri = labels == 6

tz = np.argwhere(tumor)
z = int(np.median(tz[:,0])) if len(tz) else 40
diff = ct_region - ct_orig

fig, axes = plt.subplots(1, 4, figsize=(20, 5))
axes[0].imshow(ct_orig[z], cmap='gray', origin='lower', vmin=-80, vmax=200)
axes[0].set_title(f'(a) 原版 Pixel2Cancer CT\n(肿瘤低密度+纹理)', fontsize=11); axes[0].axis('off')
axes[1].imshow(ct_region[z], cmap='gray', origin='lower', vmin=-80, vmax=200)
axes[1].set_title(f'(b) region 版（原版+区域响应）\n肿瘤区一致, 周边变化', fontsize=11); axes[1].axis('off')
im = axes[2].imshow(np.clip(diff[z], -40, 40), cmap='coolwarm', origin='lower', vmin=-40, vmax=40)
axes[2].set_title('(c) diff (HU): 肿瘤区=0\n萎缩/胰管/接触带≠0', fontsize=11)
plt.colorbar(im, ax=axes[2], fraction=0.046); axes[2].axis('off')
axes[3].imshow(ct_region[z], cmap='gray', origin='lower', vmin=-80, vmax=200)
ov = np.zeros((*ct_region[z].shape, 4), np.float32); ov[...,0]=1.0; ov[...,3]=tumor[z]*0.7
axes[3].imshow(ov, origin='lower')
ov2 = np.zeros((*ct_region[z].shape, 4), np.float32); ov2[...,0]=1.0; ov2[...,1]=0.8; ov2[...,3]=atr[z]*0.5
axes[3].imshow(ov2, origin='lower')
ov3 = np.zeros((*ct_region[z].shape, 4), np.float32); ov3[...,2]=1.0; ov3[...,3]=dd[z]*0.5
axes[3].imshow(ov3, origin='lower')
ov4 = np.zeros((*ct_region[z].shape, 4), np.float32); ov4[...,0]=0.2; ov4[...,1]=1.0; ov4[...,3]=peri[z]*0.4
axes[3].imshow(ov4, origin='lower')
axes[3].set_title('(d) 区域：肿瘤红/萎缩黄/胰管蓝/接触带绿', fontsize=11); axes[3].axis('off')
plt.suptitle(f'原版复现 + 区域响应优化 (S80 seed7, z={z}) | 未修改区Δ=0, 修改100%有原因', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0,0,1,0.92])
fig.savefig(os.path.join(FIG, 'original_vs_region_S80_seed7.png'), dpi=160, bbox_inches='tight')
plt.close(fig)
print(f'保存: {FIG}/original_vs_region_S80_seed7.png (z={z})')
