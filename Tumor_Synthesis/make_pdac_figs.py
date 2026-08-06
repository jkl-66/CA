"""高质量医学可视化：修复 GPT 指出的全部显示缺陷。
1. 肿瘤在 CT 上有低密度表现（显示合成 CT，掩码贴合病灶）
2. soft mask 半透明叠加，红绿边界渐变（非硬拼接）
3. A 场色图：健康=浅色/透明，萎缩=红色（非背景全红）
4. 掩码平滑显示（无像素块）
"""
import os, sys
import numpy as np
import torch
import SimpleITK as sitk
from scipy.ndimage import label as ndlabel
from sklearn.decomposition import PCA

os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';'
    + os.environ.get('PATH', ''))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
from run_interaction_v2 import run_bidirectional
from export_3d import smooth_tumor_mask, map_tumor_to_ct, save_3d_outputs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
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

# A 场色图：健康(1.0)=浅灰白，萎缩(<0.8)=红→黄，渐变色
atrophy_cmap = mcolors.LinearSegmentedColormap.from_list(
    'atrophy', ['#FFFFFF', '#FFEEAA', '#FFAA44', '#DD2200', '#880000'])


def make_figure(ct, mask_crop, sel, state, tumor_smooth, soft, A, ct_synth, seed, out_path):
    """4 面板：原CT / 合成CT+overlay / A场 / 3D正交投影"""
    tz, ty, tx = np.where(tumor_smooth > 0)
    best_z = int(np.median(tz))
    # 肿瘤低密度在合成CT上可见 → 掩码贴合病灶
    fig, ax = plt.subplots(2, 3, figsize=(19, 11))

    # ── 行1: 原始CT, 合成CT+overlay, A场 ──
    ct_sl = ct[best_z]
    ax[0,0].imshow(ct_sl, cmap='gray', origin='lower', vmin=-80, vmax=200)
    ax[0,0].set_title(f'(a) 原始 CT  z={best_z}', fontsize=11); ax[0,0].axis('off')

    # 合成 CT（肿瘤低密度）上的半透明 overlay
    ct_syn_sl = ct_synth[best_z]
    ax[0,1].imshow(ct_syn_sl, cmap='gray', origin='lower', vmin=-80, vmax=200)
    p_slc = (mask_crop[best_z] > 0)
    t_slc = tumor_smooth[best_z] > 0
    # 胰腺半透明绿（低 alpha，不遮 CT）
    pan_overlay = np.zeros((*ct_sl.shape, 4), dtype=np.float32)
    pan_overlay[p_slc & ~t_slc, 0] = 0.2
    pan_overlay[p_slc & ~t_slc, 1] = 0.9
    pan_overlay[p_slc & ~t_slc, 3] = 0.25
    ax[0,1].imshow(pan_overlay, origin='lower')
    # 肿瘤 soft 半透明红（soft 值渐变 → 边缘过渡）
    soft_sl = soft[best_z].copy()
    soft_sl[~sel[best_z]] = 0
    tum_overlay = np.zeros((*ct_sl.shape, 4), dtype=np.float32)
    tum_overlay[..., 0] = 1.0
    tum_overlay[..., 3] = np.clip(soft_sl, 0, 1) * 0.75  # alpha 随 soft 渐变
    ax[0,1].imshow(tum_overlay, origin='lower')
    ax[0,1].set_title(f'(b) 合成 CT + 肿瘤(红半透明) + 胰腺(绿)', fontsize=11); ax[0,1].axis('off')

    # A 场：健康=浅色，萎缩=红（只显示胰腺内）
    if A is not None:
        A_sl = np.full_like(ct_sl, np.nan)
        A_sl[sel[best_z]] = A[best_z][sel[best_z]]
        im = ax[0,2].imshow(A_sl, cmap=atrophy_cmap, origin='lower', vmin=0.4, vmax=1.0)
        ax[0,2].set_title(f'(c) 胰腺响应场 A (萎缩 {(A<0.8).sum()} vox)', fontsize=11)
        plt.colorbar(im, ax=ax[0,2], fraction=0.046)
    ax[0,2].axis('off')

    # ── 行2: 冠状/矢状切面 + 3D 正交投影 ──
    best_y = int(np.median(ty)); best_x = int(np.median(tx))
    # 冠状面
    ct_cor = ct[:, best_y, :]
    ax[1,0].imshow(ct_cor, cmap='gray', origin='lower', vmin=-80, vmax=200)
    cor_ov = np.zeros((*ct_cor.shape, 4), dtype=np.float32)
    cor_t = tumor_smooth[:, best_y, :] > 0
    cor_ov[..., 0] = 1.0; cor_ov[..., 3] = cor_t.astype(float) * 0.7
    ax[1,0].imshow(cor_ov, origin='lower')
    ax[1,0].set_title(f'(d) 冠状面 CT + 肿瘤 z={best_y}', fontsize=11); ax[1,0].axis('off')
    # 矢状面
    ct_sag = ct[:, :, best_x]
    ax[1,1].imshow(ct_sag, cmap='gray', origin='lower', vmin=-80, vmax=200)
    sag_ov = np.zeros((*ct_sag.shape, 4), dtype=np.float32)
    sag_t = tumor_smooth[:, :, best_x] > 0
    sag_ov[..., 0] = 1.0; sag_ov[..., 3] = sag_t.astype(float) * 0.7
    ax[1,1].imshow(sag_ov, origin='lower')
    ax[1,1].set_title(f'(e) 矢状面 CT + 肿瘤 x={best_x}', fontsize=11); ax[1,1].axis('off')
    # 3D 投影（三正交面投影）
    proj_z = tumor_smooth.max(axis=0)  # z 方向投影
    ax[1,2].imshow(proj_z, cmap='Reds', origin='lower', interpolation='bilinear')
    ax[1,2].set_title(f'(f) 肿瘤 3D z-投影 {tumor_smooth.sum()}vox', fontsize=11); ax[1,2].axis('off')

    n_tum = tumor_smooth.sum()
    vol = n_tum * 0.859**3
    d_eq = 2*(3*vol/(4*np.pi))**(1/3)
    plt.suptitle(f'PDAC 生成 | seed={seed} | 肿瘤={n_tum}vox 直径={d_eq:.0f}mm | 沿胰腺长轴生长',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=170, bbox_inches='tight')
    plt.close()
    print(f"saved: {out_path}")


print("=== 生成高质量可视化（5 seed）===")
for seed in SEEDS:
    res = run_bidirectional(ct_crop, mask_crop, sel, steps=200, bidirectional=True, seed=seed)
    s = res['state']
    tumor_smooth, soft = smooth_tumor_mask(s, threshold=10, sigma=0.8)
    tumor_smooth[~sel] = 0
    A = res['host'].A if res['host'] else None
    # 合成 CT（肿瘤低密度）
    ct_synth, dh = map_tumor_to_ct(ct_crop, s, tumor_smooth, delta_hu=None)
    make_figure(ct_crop, mask_crop, sel, s, tumor_smooth, soft, A, ct_synth, seed,
                os.path.join(OUT, f"pdac_{seed}_fig.png"))
print("done")
