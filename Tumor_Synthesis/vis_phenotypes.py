"""表型采样可视化：E0-E4 各取代表样本，展示肿瘤/萎缩外观/胰管响应。"""
import os
import numpy as np
import nibabel as nib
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

EARLY = 'D:/code/JHU_CA/output_early_full'
FIG = os.path.join(EARLY, 'figures')
os.makedirs(FIG, exist_ok=True)

# 找各表型的代表样本目录
import glob, re
dirs = sorted(glob.glob(os.path.join(EARLY, '*_seed*')))
samples = {}
for d in dirs:
    name = os.path.basename(d)
    phen = name.split('_seed')[0]
    if phen not in samples:
        samples[phen] = d
print("表型样本:", {k: os.path.basename(v) for k, v in samples.items()})

# 表型标签名
phen_cn = {'E0_occult': 'E0 隐匿型',
           'E1_atrophy_dominant': 'E1 萎缩主导',
           'E2_duct_dominant': 'E2 导管主导',
           'E3_small_mass': 'E3 小肿块',
           'E4_combined': 'E4 联合(低概率)'}

# 每表型 3 面板：CT / 区域标注 / A场
phens = ['E0_occult', 'E1_atrophy_dominant', 'E2_duct_dominant', 'E3_small_mass']
n = len(phens)
fig, axes = plt.subplots(n, 3, figsize=(16, 4.5 * n))
for i, phen in enumerate(phens):
    d = samples.get(phen)
    if d is None:
        continue
    ct = nib.load(os.path.join(d, 'ct.nii.gz')).get_fdata()
    tumor = nib.load(os.path.join(d, 'tumor.nii.gz')).get_fdata().astype(bool)
    A = nib.load(os.path.join(d, 'A.nii.gz')).get_fdata()
    dilated = nib.load(os.path.join(d, 'dilated_duct.nii.gz')).get_fdata().astype(bool)
    tz = np.argwhere(tumor)
    z = int(np.median(tz[:, 0])) if len(tz) else ct.shape[0] // 2
    # 面板1: CT
    axes[i, 0].imshow(ct[z], cmap='gray', origin='lower', vmin=-80, vmax=200)
    axes[i, 0].set_title(f'{phen_cn.get(phen, phen)}\n合成CT z={z}', fontsize=11)
    axes[i, 0].axis('off')
    # 面板2: 区域标注
    axes[i, 1].imshow(ct[z], cmap='gray', origin='lower', vmin=-80, vmax=200)
    ov = np.zeros((*ct[z].shape, 4), np.float32); ov[...,0]=1.0; ov[...,3]=tumor[z]*0.7
    axes[i, 1].imshow(ov, origin='lower')
    atr = (A < 0.95) & (tumor == 0)
    ov2 = np.zeros((*ct[z].shape, 4), np.float32); ov2[...,0]=1.0; ov2[...,1]=0.8; ov2[...,3]=atr[z]*0.5
    axes[i, 1].imshow(ov2, origin='lower')
    ov3 = np.zeros((*ct[z].shape, 4), np.float32); ov3[...,2]=1.0; ov3[...,3]=dilated[z]*0.5
    axes[i, 1].imshow(ov3, origin='lower')
    axes[i, 1].set_title('肿瘤(红) + 萎缩外观(黄) + 胰管(蓝)', fontsize=11)
    axes[i, 1].axis('off')
    # 面板3: A场
    A_sl = A[z].astype(np.float32)
    A_sl[ct[z] < -500] = np.nan
    im = axes[i, 2].imshow(A_sl, cmap='jet', origin='lower', vmin=0.4, vmax=1.0)
    axes[i, 2].set_title('响应场 A（萎缩=蓝绿）', fontsize=11)
    plt.colorbar(im, ax=axes[i, 2], fraction=0.046)
    axes[i, 2].axis('off')
plt.suptitle('早期表型采样器 E0-E4（不固定组合，审查意见 3）', fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(FIG, 'phenotypes_overview.png'), dpi=160, bbox_inches='tight')
plt.close(fig)
print(f"保存: {FIG}/phenotypes_overview.png")
