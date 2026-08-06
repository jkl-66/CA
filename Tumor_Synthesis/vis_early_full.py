"""早期表型验证图：肿瘤(红) + 上游萎缩(黄) + MPD扩张(蓝) + 胰腺轮廓(白)。"""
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

ROOT = 'D:/code/JHU_CA/output_early_full'
OUT = os.path.join(ROOT, 'figures')
os.makedirs(OUT, exist_ok=True)

# 3 个代表性样本
for seed in [42, 7, 123]:
    for steps in [60, 100]:
        d = os.path.join(ROOT, f'early_S{steps}_seed{seed}')
        ct = nib.load(os.path.join(d, 'ct.nii.gz')).get_fdata()
        tumor = nib.load(os.path.join(d, 'tumor.nii.gz')).get_fdata().astype(bool)
        A = nib.load(os.path.join(d, 'A.nii.gz')).get_fdata()
        dilated = nib.load(os.path.join(d, 'dilated_duct.nii.gz')).get_fdata().astype(bool)
        atrophy = (A < 0.95) & (tumor == 0)
        # 肿瘤中心 z
        tz = np.argwhere(tumor)
        if len(tz) == 0: continue
        z = int(np.median(tz[:, 0]))
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        # 原图 vs 合成图
        axes[0].imshow(ct[z], cmap='gray', origin='lower', vmin=-80, vmax=200)
        axes[0].set_title(f'seed={seed} S{steps} | 合成CT z={z}', fontsize=11); axes[0].axis('off')
        axes[1].imshow(ct[z], cmap='gray', origin='lower', vmin=-80, vmax=200)
        ov = np.zeros((*ct[z].shape, 4), np.float32)
        ov[...,0]=1.0; ov[...,3]=tumor[z]*0.7
        axes[1].imshow(ov, origin='lower')
        ov2 = np.zeros((*ct[z].shape, 4), np.float32)
        ov2[...,0]=1.0; ov2[...,1]=0.8; ov2[...,3]=atrophy[z]*0.45
        axes[1].imshow(ov2, origin='lower')
        ov3 = np.zeros((*ct[z].shape, 4), np.float32)
        ov3[...,2]=1.0; ov3[...,3]=dilated[z]*0.5
        axes[1].imshow(ov3, origin='lower')
        axes[1].set_title('肿瘤(红) + 上游萎缩(黄) + MPD扩张(蓝)', fontsize=11); axes[1].axis('off')
        # A 场
        A_sl = A[z].astype(np.float32)
        A_sl[ct[z] < -500] = np.nan  # 背景
        im = axes[2].imshow(A_sl, cmap='jet', origin='lower', vmin=0.4, vmax=1.0)
        axes[2].set_title('响应场 A（萎缩=蓝绿）', fontsize=11)
        plt.colorbar(im, ax=axes[2], fraction=0.046)
        axes[2].axis('off')
        plt.tight_layout()
        fig.savefig(os.path.join(OUT, f'early_seed{seed}_S{steps}.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)
        n_t, n_a, n_d = tumor.sum(), atrophy.sum(), dilated.sum()
        print(f'seed={seed} S{steps}: tumor={n_t}, atrophy={n_a}, duct_dil={n_d} -> {OUT}/early_seed{seed}_S{steps}.png')
print('done')
