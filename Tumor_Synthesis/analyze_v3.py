"""V3 完整分析：坏死审计 + 突破比例 + 三色图 + 病患对比，全部基于 gradient_v3。"""
import os, json
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from scipy.ndimage import label as ndlabel
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 中文字体
_font = None
for fn in ['SimHei', 'Microsoft YaHei', 'Noto Sans SC']:
    try:
        font_manager.findfont(fn, fallback_to_default=False); _font = fn; break
    except Exception:
        pass
if _font:
    matplotlib.rcParams['font.sans-serif'] = [_font, 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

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
    mask = nib.load(os.path.join(d, 'mask.nii.gz')).get_fdata()
    state = nib.load(os.path.join(d, 'state.nii.gz')).get_fdata()
    st = place(state, orig_bounds if tag == 'original' else v2_bounds)
    return ct, mask, st

# ── 1. 审计表（含突破） ──
rows = []
for tag in ['original', 'v2']:
    for steps in [50, 100, 200]:
        for seed in [42, 7, 123]:
            d = os.path.join(ROOT, f'{tag}_S{steps}_seed{seed}')
            state = nib.load(os.path.join(d, 'state.nii.gz')).get_fdata()
            mask = nib.load(os.path.join(d, 'mask.nii.gz')).get_fdata()
            alive = ((state >= 10) & (state < 160))
            nec = (state == -1)
            # 突破：state 放回全图与胰腺比较
            st_full = place(state, orig_bounds if tag == 'original' else v2_bounds)
            pan = full_mask > 0
            alive_full = ((st_full >= 10) & (st_full < 160)) & pan
            break_full = ((st_full >= 10) & (st_full < 160)) & ~pan
            rows.append(dict(tag=tag, steps=steps, seed=seed,
                             alive=int(alive.sum()), nec=int(nec.sum()),
                             nec_ratio=float(nec.sum()/max(alive.sum()+nec.sum(),1)),
                             break_ratio=float(break_full.sum()/max(alive_full.sum()+break_full.sum(),1))))
with open(os.path.join(OUT, 'audit_v3.json'), 'w', encoding='utf-8') as f:
    json.dump(rows, f, indent=1)

print("=== V3 审计（含突破比例）===")
print(f"{'method':<9}{'steps':<6}{'alive':<8}{'nec':<8}{'nec/(a+n)':<11}{'突破%':<9}")
for r in rows:
    print(f"{r['tag']:<9}{r['steps']:<6}{r['alive']:<8}{r['nec']:<8}"
          f"{r['nec_ratio']*100:<10.1f}%{r['break_ratio']*100:<8.1f}%")
print("\n=== 均值 ===")
for tag in ['original', 'v2']:
    for steps in [50, 100, 200]:
        sub = [r for r in rows if r['tag'] == tag and r['steps'] == steps]
        print(f"{tag} S{steps}: nec/(a+n)={np.mean([r['nec_ratio'] for r in sub])*100:.1f}%, "
              f"break={np.mean([r['break_ratio'] for r in sub])*100:.1f}%")

# ── 2. 三色图（seed=42, V3） ──
slices = []
for tag in ['original', 'v2']:
    for s in [50, 100, 200]:
        _, _, st = load(tag, s); slices.append(st)
z = max(range(full_mask.shape[0]), key=lambda k: sum(
    ((a[k] >= 10) & (a[k] < 160)).sum() for a in slices))
fig, axes = plt.subplots(2, 3, figsize=(19, 12))
for i, tag in enumerate(['original', 'v2']):
    for j, s in enumerate([50, 100, 200]):
        ct, _, st = load(tag, s)
        alive = (st >= 10) & (st < 160)
        nec = (st == -1)
        a_n, n_n = int(alive.sum()), int(nec.sum())
        fr = n_n/max(a_n+n_n,1)*100; fa = n_n/max(a_n,1)*100
        br = int((alive & (full_mask==0)).sum())
        ax = axes[i, j]
        ax.imshow(ct[z], cmap='gray', origin='lower', vmin=-80, vmax=220)
        ov = np.zeros((*alive[z].shape, 4), np.float32)
        ov[...,0]=.95; ov[...,1]=.1; ov[...,2]=.1; ov[...,3]=alive[z]*.7
        ax.imshow(ov, origin='lower')
        no = np.zeros((*nec[z].shape, 4), np.float32)
        no[...,0]=.1; no[...,1]=.4; no[...,2]=.95; no[...,3]=nec[z]*.85
        ax.imshow(no, origin='lower')
        pm = full_mask[z] == 1
        ax.contour(pm, levels=[0.5], colors='yellow', linewidths=0.8, alpha=0.9)
        tag_cn = '原版 Pixel2Cancer' if tag == 'original' else 'V3'
        ax.set_title(f'{tag_cn} | S{s} | z={z}\n存活={a_n:,} 坏死={n_n:,} 突破={br:,}\n'
                     f'坏死占比={fr:.1f}%  坏死/存活={fa:.1f}%', fontsize=11)
        ax.axis('off')
fig.suptitle('V3 完整对比 | 红=存活 蓝=坏死 黄=胰腺轮廓 | 坐标对齐', fontsize=15, fontweight='bold')
plt.tight_layout(rect=[0,0,1,0.94])
fig.savefig(os.path.join(OUT, 'v3_alive_necrosis_breakthrough_seed42.png'), dpi=170, bbox_inches='tight')
plt.close(fig)
print(f'\n图: {OUT}/v3_alive_necrosis_breakthrough_seed42.png (z={z})')
