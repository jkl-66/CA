"""生成真正原版（MrGiovanni 无 hypoxia）与 V2 的 NIfTI，供 ITK-SNAP 直接查看对比。

输出：
  output_nifti/original_PANCREAS_0001/{mask,ct,state}.nii.gz   (真正原版)
  output_nifti/v2_PANCREAS_0001/{mask,ct,state,A}.nii.gz       (我们 V2)
"""
import os, sys, random
import numpy as np
import torch
import SimpleITK as sitk
import nibabel as nib
from scipy.ndimage import label as ndlabel

os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';'
    + os.environ.get('PATH', ''))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
from utils import Quantify, map_to_CT_value, get_predefined_texture
from cellular.cellular import update_cellular  # 原版 kernel 包装
from run_interaction_v2 import run_bidirectional
from export_3d import smooth_tumor_mask, map_tumor_to_ct

DATA_DIR = "G:/JHU_CA"
OUT = "D:/code/JHU_CA/output_nifti"
os.makedirs(OUT, exist_ok=True)
AFFINE = np.eye(4); AFFINE[0,0]=AFFINE[1,1]=0.859; AFFINE[2,2]=1.0


def grow_tumor_original(current_state, density_organ_state, kernel_size, steps,
                        organ_hu_lowerbound, organ_standard_val, outrange_standard_val,
                        threshold, core_point, args):
    """MrGiovanni 官方 grow_tumor（无 hypoxia，逐行对照）。"""
    death_flag = False
    for i in range(steps + 1):
        current_state = update_cellular(
            current_state, density_organ_state, kernel_size,
            (organ_hu_lowerbound, organ_standard_val, outrange_standard_val, threshold),
            death_flag).clamp(max=(outrange_standard_val + 2))
    death = np.random.randint(0, 2)
    if death == 0 and steps > 30:
        death_flag = True
        current_state = current_state.cpu().numpy().copy()
        current_state[current_state >= outrange_standard_val] = 0
        current_state[current_state >= threshold] = threshold
        core_point = np.array(core_point)
        num_death_point = np.random.randint(1, core_point.shape[0] + 1)
        random_index = np.random.choice(core_point.shape[0], size=core_point.shape[0], replace=False)
        death_point = core_point[random_index]
        current_state[death_point[:,0], death_point[:,1], death_point[:,2]] = -1
        for point in death_point:
            idx_x, idx_y, idx_z = point
            num_expend = np.random.randint(5, 20)
            bias = steps / 10 - 2
            for _ in range(num_expend):
                off = np.random.randint(-bias, bias, 3)
                try:
                    if current_state[idx_x+off[0], idx_y+off[1], idx_z+off[2]] == threshold:
                        current_state[idx_x+off[0], idx_y+off[1], idx_z+off[2]] = -1
                except IndexError:
                    pass
        current_state = torch.tensor(current_state, dtype=torch.int32).cuda(args.gpu)
        for i in range(int(steps / 7 + 1)):
            current_state = update_cellular(
                current_state, density_organ_state, kernel_size,
                (organ_hu_lowerbound, organ_standard_val, outrange_standard_val, threshold),
                death_flag).clamp(max=(outrange_standard_val + 2))
    state = current_state.cpu().numpy().copy()
    if not death_flag:
        state[state >= outrange_standard_val] = 0
        state[state >= threshold] = threshold
    return state, death_flag


class _Args:
    def __init__(self): self.gpu = 0


def run_original_pipeline(img, mask, steps=200, seed=42):
    """MrGiovanni 原版完整流程（无 hypoxia），返回 (img_out_full, mask_out_full, state_crop)。"""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    org = np.where(np.isin(mask, [1, 2]))
    min_x,max_x = np.min(org[0]),np.max(org[0])
    min_y,max_y = np.min(org[1]),np.max(org[1])
    min_z,max_z = np.min(org[2]),np.max(org[2])
    crop_img  = img[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1].copy()
    crop_mask = mask[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1]
    sel = np.isin(crop_mask, [1, 2])
    processed = crop_img.copy()
    processed[~sel] = 160; processed[processed > 160] = 160
    proc_organ, density_map = Quantify(processed, 100, 0, 160)
    state = torch.tensor(proc_organ, dtype=torch.int32).cuda(0)
    density_state = torch.tensor(density_map, dtype=torch.int32).cuda(0)
    valid = np.argwhere(proc_organ == 0)
    sp = valid[np.random.choice(valid.shape[0])]
    core = [sp]
    state[sp[0], sp[1], sp[2]] = 5
    tumor_out, death_flag = grow_tumor_original(
        state, density_state, (3,3,3), steps, 100, 0, 160, 10, core, _Args())
    # 原版 CT 映射（需 texture，裁剪到 crop 尺寸）
    texture = get_predefined_texture((200,200,200), 6, 4)
    D,H,W = crop_img.shape
    sy = np.random.randint(0, texture.shape[0]-D) if texture.shape[0]>D else 0
    sx = np.random.randint(0, texture.shape[1]-H) if texture.shape[1]>H else 0
    sz = np.random.randint(0, texture.shape[2]-W) if texture.shape[2]>W else 0
    texture_crop = texture[sy:sy+D, sx:sx+H, sz:sz+W]
    start = (0,0,0)
    img_out_crop = map_to_CT_value(crop_img, tumor_out, texture_crop, density_map,
                                   10, 160, 100, 0, start, death_flag, 'pancreas')
    # mask
    tumor_out[crop_mask == 0] = 0
    mask_tumor = np.zeros_like(mask)
    mask_tumor[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = tumor_out
    mask_tumor[mask_tumor > 0] = 1
    mask_tumor[mask == 0] = 0
    mask_out = mask + mask_tumor
    mask_out[mask_out > 2] = 2
    # 全图 CT
    img_out_full = img.copy()
    img_out_full[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = img_out_crop
    return img_out_full, mask_out, tumor_out


print("=== 生成原版与 V2 的 NIfTI ===")
ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
img = sitk.GetArrayFromImage(ct).astype(np.float32)
mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]

# ── 原版 ──
print("\n[原版] 生成中...")
img_orig, mask_orig, state_orig = run_original_pipeline(img, mask, steps=200, seed=42)
n_orig = (mask_orig > 1).sum()
print(f"  原版: 肿瘤={n_orig}vox, 坏死={ (state_orig==-1).sum() }")
odir = os.path.join(OUT, "original_PANCREAS_0001"); os.makedirs(odir, exist_ok=True)
nib.save(nib.Nifti1Image(img_orig.astype(np.float32), AFFINE), os.path.join(odir, "ct.nii.gz"))
nib.save(nib.Nifti1Image(mask_orig.astype(np.uint8), AFFINE), os.path.join(odir, "mask.nii.gz"))
nib.save(nib.Nifti1Image(state_orig.astype(np.int16), AFFINE), os.path.join(odir, "state.nii.gz"))

# ── V2 ──
print("[V2] 生成中...")
zs,ys,xs = np.where(mask > 0)
z0,z1 = max(zs.min()-5,0), min(zs.max()+6, img.shape[0])
y0,y1 = max(ys.min()-5,0), min(ys.max()+6, img.shape[1])
x0,x1 = max(xs.min()-5,0), min(xs.max()+6, img.shape[2])
ct_crop = img[z0:z1, y0:y1, x0:x1].copy()
mask_crop = mask[z0:z1, y0:y1, x0:x1]
sel = (mask_crop > 0)
res = run_bidirectional(ct_crop, mask_crop, sel, steps=200, bidirectional=True, seed=42)
s = res['state']
tumor, _ = smooth_tumor_mask(s, threshold=10, sigma=0.8); tumor[~sel] = 0
A = res['host'].A
ct_syn, dh = map_tumor_to_ct(ct_crop, s, tumor, delta_hu=None, early=False)
# 放回全图
img_v2 = img.copy()
img_v2[z0:z1, y0:y1, x0:x1] = ct_syn
mask_v2 = mask.copy()
mask_v2[z0:z1, y0:y1, x0:x1][tumor > 0] = 2
n_v2 = (mask_v2 == 2).sum()
print(f"  V2: 肿瘤={n_v2}vox, 坏死={ (s==-1).sum() }, 萎缩={ ((A<0.8)&sel).sum() }")
vdir = os.path.join(OUT, "v2_PANCREAS_0001"); os.makedirs(vdir, exist_ok=True)
nib.save(nib.Nifti1Image(img_v2.astype(np.float32), AFFINE), os.path.join(vdir, "ct.nii.gz"))
nib.save(nib.Nifti1Image(mask_v2.astype(np.uint8), AFFINE), os.path.join(vdir, "mask.nii.gz"))
nib.save(nib.Nifti1Image(s.astype(np.int16), AFFINE), os.path.join(vdir, "state.nii.gz"))
nib.save(nib.Nifti1Image(A.astype(np.float32), AFFINE), os.path.join(vdir, "A.nii.gz"))

print(f"\n输出目录（ITK-SNAP 打开对比）：")
print(f"  原版: {odir}/  (ct.nii.gz, mask.nii.gz, state.nii.gz)")
print(f"  V2:   {vdir}/  (ct.nii.gz, mask.nii.gz, state.nii.gz, A.nii.gz)")
print(f"\nmask 标签: 1=胰腺, 2=肿瘤")
print(f"对比要点: 肿瘤形态/是否外溢/坏死表现/胰腺萎缩(仅V2有A)")
