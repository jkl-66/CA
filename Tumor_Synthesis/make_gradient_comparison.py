import os, json
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = r'D:/code/JHU_CA/output_nifti/gradient'
OUT = r'D:/code/JHU_CA/output_nifti/gradient/comparison'
os.makedirs(OUT, exist_ok=True)
seed = 42
steps_list = [50, 100, 200]

with open(os.path.join(ROOT, 'summary.json'), encoding='utf-8') as f:
    summary = json.load(f)

# Select one slice consistently: the slice with the largest V2 tumor area across steps.
v2_states = {}
for steps in steps_list:
    arr = nib.load(os.path.join(ROOT, f'v2_S{steps}_seed{seed}', 'state.nii.gz')).get_fdata()
    v2_states[steps] = arr
score = {z: sum(((a >= 10) & (a < 160))[z].sum() for a in v2_states.values()) for z in range(next(iter(v2_states.values())).shape[0])}
z = max(score, key=score.get)

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
for j, steps in enumerate(steps_list):
    for i, tag in enumerate(['original', 'v2']):
        d = os.path.join(ROOT, f'{tag}_S{steps}_seed{seed}')
        ct = nib.load(os.path.join(d, 'ct.nii.gz')).get_fdata()
        state = nib.load(os.path.join(d, 'state.nii.gz')).get_fdata()
        ax = axes[i, j]
        ax.imshow(ct[z], cmap='gray', origin='lower', vmin=-80, vmax=220)
        tumor = (state[z] >= 10) & (state[z] < 160)
        nec = state[z] == -1
        ov = np.zeros((*tumor.shape, 4), dtype=np.float32)
        ov[..., 0] = 0.95; ov[..., 1] = 0.12; ov[..., 2] = 0.08; ov[..., 3] = tumor * 0.65
        ax.imshow(ov, origin='lower')
        no = np.zeros((*nec.shape, 4), dtype=np.float32)
        no[..., 0] = 0.1; no[..., 1] = 0.35; no[..., 2] = 0.95; no[..., 3] = nec * 0.8
        ax.imshow(no, origin='lower')
        ax.set_title(f'{"原版 Pixel2Cancer" if tag == "original" else "V2"} | {steps} steps | z={z}\n红=存活肿瘤  蓝=坏死', fontsize=12)
        ax.axis('off')
fig.suptitle('同一病例、同一 seed 的官方原版与 V2 对比', fontsize=16, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(OUT, 'original_vs_v2_gradient_seed42.png'), dpi=180, bbox_inches='tight')
plt.close(fig)

# Three orthogonal views for S200 V2 and original.
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
for i, tag in enumerate(['original', 'v2']):
    d = os.path.join(ROOT, f'{tag}_S200_seed{seed}')
    ct = nib.load(os.path.join(d, 'ct.nii.gz')).get_fdata()
    state = nib.load(os.path.join(d, 'state.nii.gz')).get_fdata()
    tumor = state >= 10
    zc, yc, xc = [int(v) for v in np.mean(np.argwhere(tumor), axis=0)]
    views = [ct[zc], ct[:, yc, :], ct[:, :, xc]]
    masks = [tumor[zc], tumor[:, yc, :], tumor[:, :, xc]]
    necs = [state[zc] == -1, state[:, yc, :] == -1, state[:, :, xc] == -1]
    names = ['轴向', '冠状', '矢状']
    for j in range(3):
        ax = axes[i, j]
        ax.imshow(views[j], cmap='gray', origin='lower', vmin=-80, vmax=220)
        ov = np.zeros((*masks[j].shape, 4), dtype=np.float32)
        ov[..., 0] = 0.95; ov[..., 1] = 0.12; ov[..., 2] = 0.08; ov[..., 3] = masks[j] * 0.65
        ax.imshow(ov, origin='lower')
        no = np.zeros((*necs[j].shape, 4), dtype=np.float32)
        no[..., 2] = 1.0; no[..., 3] = necs[j] * 0.8
        ax.imshow(no, origin='lower')
        ax.set_title(f'{"原版" if tag == "original" else "V2"} S200 | {names[j]}', fontsize=12)
        ax.axis('off')
fig.suptitle('S200 三正交视图：红=存活肿瘤，蓝=坏死', fontsize=16, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(OUT, 'original_vs_v2_S200_orthogonal.png'), dpi=180, bbox_inches='tight')
plt.close(fig)

print(f'z_slice={z}')
print(os.path.join(OUT, 'original_vs_v2_gradient_seed42.png'))
print(os.path.join(OUT, 'original_vs_v2_S200_orthogonal.png'))
