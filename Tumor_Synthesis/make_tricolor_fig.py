"""三色对比图：存活(红) / 坏死(蓝) / 胰腺轮廓(黄)，统一坐标，标题带明确数字。"""
import os
import numpy as np
import nibabel as nib
import SimpleITK as sitk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = 'D:/code/JHU_CA/output_nifti/gradient'
OUT = os.path.join(ROOT, 'comparison')
os.makedirs(OUT, exist_ok=True)

lbl = sitk.ReadImage('G:/JHU_CA/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz')
full_mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
zs, ys, xs = np.where(full_mask > 0)
orig_bounds = (zs.min(), zs.max(), ys.min(), ys.max(), xs.min(), xs.max())
v2_bounds = (max(zs.min()-5,0), min(zs.max()+6, full_mask.shape[0])-1,
             max(ys.min()-5,0), min(ys.max()+6, full_mask.shape[1])-1,
             max(xs.min()-5,0), min(xs.max()+6, full_mask.shape[2])-1)

def place(arr, bounds):
    z0, z1, y0, y1, x0, x1 = bounds
    out = np.zeros(full_mask.shape, dtype=arr.dtype)
    out[z0:z1+1, y0:y1+1, x0:x1+1] = arr
    return out

def load(tag, steps, seed=42):
    d = os.path.join(ROOT, f'{tag}_S{steps}_seed{seed}')
    ct = nib.load(os.path.join(d, 'ct.nii.gz')).get_fdata()
    state = nib.load(os.path.join(d, 'state.nii.gz')).get_fdata()
    st = place(state, orig_bounds if tag == 'original' else v2_bounds)
    return ct, st

seed = 42
steps_list = [50, 100, 200]
# 选最大肿瘤占据的 z
slices = []
for tag in ['original', 'v2']:
    for s in steps_list:
        _, st = load(tag, s); slices.append(st)
z = max(range(full_mask.shape[0]), key=lambda k: sum(
    ((a[k] >= 10) & (a[k] < 160)).sum() for a in slices))

fig, axes = plt.subplots(2, 3, figsize=(19, 12))
for i, tag in enumerate(['original', 'v2']):
    for j, s in enumerate(steps_list):
        ct, st = load(tag, s)
        alive = (st >= 10) & (st < 160)
        nec = (st == -1)
        a_n = alive.sum(); n_n = nec.sum()
        ntot = a_n + n_n
        fr = n_n / max(ntot, 1) * 100
        fa = n_n / max(a_n, 1) * 100
        ax = axes[i, j]
        ax.imshow(ct[z], cmap='gray', origin='lower', vmin=-80, vmax=220)
        # 存活：红
        ov = np.zeros((*alive[z].shape, 4), np.float32)
        ov[..., 0] = 0.95; ov[..., 1] = 0.1; ov[..., 2] = 0.1; ov[..., 3] = alive[z] * 0.7
        ax.imshow(ov, origin='lower')
        # 坏死：蓝
        no = np.zeros((*nec[z].shape, 4), np.float32)
        no[..., 0] = 0.1; no[..., 1] = 0.4; no[..., 2] = 0.95; no[..., 3] = nec[z] * 0.85
        ax.imshow(no, origin='lower')
        # 胰腺轮廓：黄线
        pm = full_mask[z] == 1
        from scipy.ndimage import binary_dilation
        edge = pm & ~binary_dilation(pm, iterations=0)
        ax.contour(pm, levels=[0.5], colors='yellow', linewidths=0.8, alpha=0.9)
        tag_cn = '原版 Pixel2Cancer' if tag == 'original' else 'V2'
        ax.set_title(f'{tag_cn} | S{s} | z={z}\n'
                     f'存活={a_n:,}  坏死={n_n:,}\n'
                     f'坏死/(存活+坏死)={fr:.1f}%   坏死/存活={fa:.1f}%',
                     fontsize=11, color='black')
        ax.axis('off')
fig.suptitle('同一病例/seed/切片 | 红=存活肿瘤 蓝=坏死 黄=胰腺轮廓 | 坐标已对齐', fontsize=15, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(os.path.join(OUT, 'alive_necrosis_pancreas_seed42.png'), dpi=170, bbox_inches='tight')
plt.close(fig)
print(f'saved alive_necrosis_pancreas_seed42.png (z={z})')
