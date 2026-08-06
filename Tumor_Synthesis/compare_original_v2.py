"""并排对比：原版 Pixel2Cancer vs V2（同病例、同步数）。输出 4 面板对比图 + 指标。"""
import os, sys, random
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
from utils import get_predefined_texture, generate_tumor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
_font = None
for fn in ['SimHei','Microsoft YaHei','Noto Sans SC']:
    try: font_manager.findfont(fn, fallback_to_default=False); _font=fn; break
    except: pass
if _font: matplotlib.rcParams['font.sans-serif']=[_font,'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus']=False

DATA_DIR = "G:/JHU_CA"
OUT = "D:/code/JHU_CA/output_interaction_v2"
os.makedirs(OUT, exist_ok=True)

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

class _Args:
    def __init__(self): self.gpu = 0


def metrics(tum, spacing=0.859):
    n = tum.sum()
    if n == 0: return dict(n=0)
    tz,ty,tx = np.where(tum)
    ev = PCA(n_components=3).fit(np.stack([tz,ty,tx],axis=1)).explained_variance_
    elong = ev[0]/ev[2] if ev[2]>0 else 1
    d = 2*(3*n*spacing**3/(4*np.pi))**(1/3)
    lbl,nf = ndlabel(tum.astype(np.uint8))
    sizes=[(lbl==i).sum() for i in range(1,nf+1)] if nf else [0]
    return dict(n=n, d=d, elong=elong, ncomp=nf, maxcomp=max(sizes)/max(n,1)*100 if n else 0)


print("=== 原版 Pixel2Cancer vs V2 (seed=42, steps=200) ===")
# 原版
random.seed(42); np.random.seed(42); torch.manual_seed(42)
texture = get_predefined_texture((200,200,200), 6, 4)
img_orig, mask_orig = generate_tumor(
    img.copy(), mask.copy(), texture, 200, (3,3,3), 0, 100, 160, 10, 'pancreas', _Args())
tum_orig = mask_orig > 1
m_orig = metrics(tum_orig)

# V2
from export_3d import smooth_tumor_mask
res_v2 = run_bidirectional(ct_crop, mask_crop, sel, steps=200, bidirectional=True, seed=42)
s_v2 = res_v2['state']
tum_v2, _ = smooth_tumor_mask(s_v2, threshold=10, sigma=0.8)
tum_v2 = (tum_v2>0) & sel  # 坏死实心，非 state>=10 排除
m_v2 = metrics(tum_v2)

print(f"原版: 肿瘤={m_orig['n']}vox d={m_orig['d']:.0f}mm elong={m_orig['elong']:.2f} comp={m_orig['ncomp']} max={m_orig['maxcomp']:.0f}%")
print(f"V2:   肿瘤={m_v2['n']}vox d={m_v2['d']:.0f}mm elong={m_v2['elong']:.2f} comp={m_v2['ncomp']} max={m_v2['maxcomp']:.0f}%")

# 切片
oz = np.argwhere(tum_orig); best_z_o = int(np.median(oz[:,0])) if len(oz) else img.shape[0]//2
vz = np.argwhere(tum_v2);  best_z_v = int(np.median(vz[:,0])) if len(vz) else ct_crop.shape[0]//2

fig, ax = plt.subplots(1, 4, figsize=(22, 5.5))
# 1 原版 CT+肿瘤
ax[0].imshow(img[best_z_o], cmap='gray', origin='lower', vmin=-80, vmax=200)
ov = np.zeros((*img[best_z_o].shape,4), dtype=np.float32)
ov[...,0]=1.0; ov[...,3]=(tum_orig[best_z_o]).astype(float)*0.7
ax[0].imshow(ov, origin='lower')
ax[0].set_title(f'原版 Pixel2Cancer CT+肿瘤\n{m_orig["n"]}vox d={m_orig["d"]:.0f}mm', fontsize=11); ax[0].axis('off')
# 2 原版 mask
m_sl = np.zeros((*img[best_z_o].shape,3)); m_sl[tum_orig[best_z_o],0]=1.0
ax[1].imshow(m_sl, origin='lower'); ax[1].set_title(f'原版 mask elong={m_orig["elong"]:.2f}', fontsize=11); ax[1].axis('off')
# 3 V2 CT+肿瘤
ax[2].imshow(ct_crop[best_z_v], cmap='gray', origin='lower', vmin=-80, vmax=200)
ov2 = np.zeros((*ct_crop[best_z_v].shape,4), dtype=np.float32)
ov2[...,0]=1.0; ov2[...,3]=(tum_v2[best_z_v]).astype(float)*0.7
ax[2].imshow(ov2, origin='lower')
ax[2].set_title(f'V2（阻力+边界+压力场）CT+肿瘤\n{m_v2["n"]}vox d={m_v2["d"]:.0f}mm', fontsize=11); ax[2].axis('off')
# 4 V2 mask
m2_sl = np.zeros((*ct_crop[best_z_v].shape,3)); m2_sl[tum_v2[best_z_v],0]=1.0
ax[3].imshow(m2_sl, origin='lower'); ax[3].set_title(f'V2 mask elong={m_v2["elong"]:.2f}', fontsize=11); ax[3].axis('off')

plt.suptitle('Pixel2Cancer 原版 vs V2（同 seed=42, 200 步）', fontsize=15, fontweight='bold')
plt.tight_layout(rect=[0,0,1,0.93])
plt.savefig(os.path.join(OUT, 'compare_original_vs_v2.png'), dpi=170, bbox_inches='tight')
plt.close()
print(f"\n对比图: {OUT}/compare_original_vs_v2.png")
