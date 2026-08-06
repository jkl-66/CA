"""Generate 4-panel comparison: no_treatment vs chemotherapy vs targeted vs radiation"""
import os, sys

# Fix DLL path
import torch
os.environ['PATH'] = (
    r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';'
    + os.environ.get('PATH', '')
)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

_font = None
for fn in ['SimHei', 'Microsoft YaHei', 'Noto Sans SC']:
    try:
        font_manager.findfont(fn, fallback_to_default=False); _font = fn; break
    except: continue
if _font: matplotlib.rcParams['font.sans-serif'] = [_font, 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from medical_world_model.simulate_treatment import run_treatment, TREATMENTS, CT_CROP, MASK_CROP
from medical_world_model.treatment_protocols import get_treatment_params

# Run all treatments
results = {}
for tx in ['no_treatment', 'chemotherapy', 'targeted_therapy', 'radiation']:
    print(f"Running {tx}...")
    results[tx] = run_treatment(tx, seed=42, steps=200)

# Find best common z-slice
all_zs = []
for res in results.values():
    zs = np.argwhere(res['tumor'])
    if len(zs) > 0: all_zs.append(np.median(zs[:, 0]))
best_z = int(np.median(all_zs)) if all_zs else CT_CROP.shape[0] // 2

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
tx_list = ['no_treatment', 'chemotherapy', 'targeted_therapy', 'radiation']

for col, tx in enumerate(tx_list):
    res = results[tx]
    info = TREATMENTS[tx]
    params = get_treatment_params(tx, 200)
    state = res['state']
    tumor = res['tumor']
    
    # Row 0: CT + overlay
    ct_sl = CT_CROP[best_z]
    p_sl = (MASK_CROP[best_z] > 0)
    t_sl = tumor[best_z]
    
    axes[0, col].imshow(ct_sl, cmap='gray', origin='lower', vmin=-100, vmax=300)
    
    ov = np.zeros((*ct_sl.shape, 3), dtype=np.float32)
    g = np.clip((ct_sl + 150) / 450, 0, 1)
    ov[..., 0] = ov[..., 1] = ov[..., 2] = g
    ov[p_sl & ~t_sl, 1] = 0.45
    ov[p_sl & ~t_sl, 0] = 0.15
    ov[t_sl, 0] = 0.95
    ov[t_sl, 1] = 0.05
    
    # Also show dead cells
    dead_sl = (state[best_z] == -1)
    ov[dead_sl, :] = [0.2, 0.2, 0.8]  # blue for dead
    
    axes[0, col].imshow(ov, origin='lower')
    axes[0, col].set_title(f"{info['label']}\n肿瘤{res['n_tumor']}vox 死亡{res['n_dead']}vox",
                          fontsize=11, color=info['color'])
    axes[0, col].axis('off')
    
    # Row 1: state heatmap
    s_slice = state[best_z].astype(np.float32)
    s_slice = np.clip(s_slice / 10, 0, 1)
    s_slice[MASK_CROP[best_z] == 0] = 0
    im = axes[1, col].imshow(s_slice, cmap='inferno', origin='lower', vmin=0, vmax=1)
    axes[1, col].set_title(f"State heatmap\n径={res['eq_diam_mm']:.0f}mm 致死:{-29*100:.0f}%" , fontsize=11)
    axes[1, col].axis('off')
    if col == 3:
        plt.colorbar(im, ax=axes[1, col], fraction=0.046)

fig.suptitle("MeWM: Treatment Simulation via Interaction-Field CA\n"
             "同一胰腺, 同一种子, 不同治疗方案 → 不同肿瘤演化结果",
             fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.94])

out_path = "D:/code/JHU_CA/medical_world_model/output/treatment_comparison.png"
plt.savefig(out_path, dpi=180, bbox_inches='tight')
plt.close()
print(f"\nSaved: {out_path}")
