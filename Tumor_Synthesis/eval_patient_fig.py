"""Control-variable comparison: same seed, same steps, only patient_info changes
Output: comparison figure showing 3 patient profiles side by side
"""
import sys, os, random, numpy as np, torch, SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, 'D:/code/JHU_CA/Tumor_Synthesis')
from run_fields_v3 import generate, Args

DATA_DIR = "G:/JHU_CA"
OUT_DIR = "D:/code/JHU_CA/output_comparison_patient"

ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
img = sitk.GetArrayFromImage(ct).astype(np.float32)
mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]
os.makedirs(OUT_DIR, exist_ok=True)

args = Args(gpu=0)
seed = 42

profiles = [
    ("低风险 45F", {'age':45,'sex':'F','smoker':False,'bmi':22,'diabetes':False}),
    ("基线 70M",   {'age':70,'sex':'M','smoker':False,'bmi':22,'diabetes':False}),
    ("高风险 75M吸烟肥胖DM", {'age':75,'sex':'M','smoker':True,'bmi':32,'diabetes':True}),
]

results = []
for label, pinfo in profiles:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    img_out, mask_out, n_raw, n_final, _ = generate(img.copy(), mask.copy(), 100, args, patient_info=pinfo)
    results.append((label, img_out, mask_out, n_final))

# 找共同的best_z
all_zs = []
for _, _, m, _ in results:
    zs = np.argwhere(m > 1)
    if len(zs): all_zs.append(np.median(zs[:, 0]))
best_z = int(np.median(all_zs)) if all_zs else img.shape[0]//2

# 三面板对比图
fig, axes = plt.subplots(3, 4, figsize=(18, 12))

for row, (label, img_out, mask_out, n_final) in enumerate(results):
    d = 2 * (3 * n_final * 0.859**3 / (4*np.pi))**(1/3)
    
    # CT
    axes[row, 0].imshow(img[best_z], cmap='gray', origin='lower', vmin=-100, vmax=300)
    axes[row, 0].set_title(f'原始CT (z={best_z})', fontsize=10)
    axes[row, 0].axis('off')
    
    # 原始CT + 肿瘤overlay
    p_slc = (mask[best_z] > 0)
    t_slc = (mask_out[best_z] > 1)
    ov = np.zeros((*img[best_z].shape, 3), dtype=np.float32)
    g = np.clip((img[best_z] + 150) / 450, 0, 1)
    ov[..., 0] = ov[..., 1] = ov[..., 2] = g
    ov[p_slc & ~t_slc, 1] = 0.45
    ov[p_slc & ~t_slc, 0] = 0.15
    ov[t_slc, 0] = 0.95
    ov[t_slc, 1] = 0.05
    axes[row, 1].imshow(ov, origin='lower')
    axes[row, 1].set_title(f'{label}\n胰腺(绿)+肿瘤(红)', fontsize=10)
    axes[row, 1].axis('off')
    
    # 合成CT (带肿瘤)
    axes[row, 2].imshow(img_out[best_z], cmap='gray', origin='lower', vmin=-100, vmax=300)
    axes[row, 2].set_title(f'合成CT\n{n_final}vox d={d:.0f}mm', fontsize=10)
    axes[row, 2].axis('off')
    
    # 肿瘤mask单独
    t_show = np.zeros((*img[best_z].shape, 3), dtype=np.float32)
    t_show[t_slc, 0] = 0.9
    t_show[t_slc, 1] = 0.1
    axes[row, 3].imshow(t_show, origin='lower')
    axes[row, 3].set_title(f'肿瘤mask\n{n_final}vox', fontsize=10)
    axes[row, 3].axis('off')

plt.suptitle(f"Control Variable: 同seed={seed}, steps=100, 仅病患信息不同", fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(os.path.join(OUT_DIR, "patient_comparison.png"), dpi=180, bbox_inches='tight')
plt.close()
print(f"对比图: {os.path.join(OUT_DIR, 'patient_comparison.png')}")
