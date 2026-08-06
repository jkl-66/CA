"""步数梯度对比生成：官方 vs V2，各 3 组步数 x 3 seed，全部保存 NIfTI。

输出: output_nifti/gradient/{original,v2}_S{steps}_seed{seed}/{ct,mask,state}[,A].nii.gz
"""
import os, sys, random, json
import numpy as np
import torch
import SimpleITK as sitk
import nibabel as nib

os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';'
    + os.environ.get('PATH', ''))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
from utils import Quantify, map_to_CT_value, get_predefined_texture
from cellular.cellular import update_cellular
from run_interaction_v2 import run_bidirectional
from export_3d import smooth_tumor_mask, map_tumor_to_ct

DATA_DIR = "G:/JHU_CA"
OUT = "D:/code/JHU_CA/output_nifti/gradient"
AFFINE = np.eye(4); AFFINE[0,0]=AFFINE[1,1]=0.859; AFFINE[2,2]=1.0

STEPS = [50, 100, 200]   # 少/中/多
SEEDS = [42, 7, 123]


def grow_tumor_original(current_state, density_organ_state, kernel_size, steps,
                        organ_hu_lowerbound, organ_standard_val, outrange_standard_val,
                        threshold, core_point, args):
    """MrGiovanni 官方 grow_tumor（无 hypoxia，逐行对照）。"""
    death_flag = False
    for i in range(steps + 1):
        current_state = update_cellular(
            current_state, density_organ_state, (kernel_size[0], kernel_size[1], kernel_size[2]),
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
                current_state, density_organ_state, (kernel_size[0], kernel_size[1], kernel_size[2]),
                (organ_hu_lowerbound, organ_standard_val, outrange_standard_val, threshold),
                death_flag).clamp(max=(outrange_standard_val + 2))
    state = current_state.cpu().numpy().copy()
    if not death_flag:
        state[state >= outrange_standard_val] = 0
        state[state >= threshold] = threshold
    return state, death_flag


class _Args:
    def __init__(self): self.gpu = 0


def run_original(img, mask, steps, seed):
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
    texture = get_predefined_texture((200,200,200), 6, 4)
    D,H,W = crop_img.shape
    texture_crop = texture[:D, :H, :W]
    img_out_crop = map_to_CT_value(crop_img, tumor_out, texture_crop, density_map,
                                   10, 160, 100, 0, (0,0,0), death_flag, 'pancreas')
    tumor_out[crop_mask == 0] = 0
    mask_tumor = np.zeros_like(mask)
    mask_tumor[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = tumor_out
    mask_tumor[mask_tumor > 0] = 1
    mask_tumor[mask == 0] = 0
    mask_out = mask + mask_tumor
    mask_out[mask_out > 2] = 2
    img_out_full = img.copy()
    img_out_full[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = img_out_crop
    return img_out_full, mask_out, tumor_out, death_flag


def run_v2(img, mask, steps, seed):
    zs,ys,xs = np.where(mask > 0)
    z0,z1 = max(zs.min()-5,0), min(zs.max()+6, img.shape[0])
    y0,y1 = max(ys.min()-5,0), min(ys.max()+6, img.shape[1])
    x0,x1 = max(xs.min()-5,0), min(xs.max()+6, img.shape[2])
    ct_crop = img[z0:z1, y0:y1, x0:x1].copy()
    mask_crop = mask[z0:z1, y0:y1, x0:x1]
    sel = (mask_crop > 0)
    res = run_bidirectional(ct_crop, mask_crop, sel, steps=steps, bidirectional=True, seed=seed)
    s = res['state']
    tumor, _ = smooth_tumor_mask(s, threshold=10, sigma=0.8)  # V3: 保留胰腺外（突破 T3）
    A = res['host'].A
    ct_syn, dh = map_tumor_to_ct(ct_crop, s, tumor, delta_hu=None, early=False)
    img_v2 = img.copy(); img_v2[z0:z1, y0:y1, x0:x1] = ct_syn
    mask_v2 = mask.copy(); mask_v2[z0:z1, y0:y1, x0:x1][tumor > 0] = 2
    return img_v2, mask_v2, s, A


def main():
    ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
    lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
    img = sitk.GetArrayFromImage(ct).astype(np.float32)
    mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
    if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]

    summary = []
    for tag, fn in [("original", run_original), ("v2", run_v2)]:
        for steps in STEPS:
            for seed in SEEDS:
                d = os.path.join(OUT, f"{tag}_S{steps}_seed{seed}")
                os.makedirs(d, exist_ok=True)
                if tag == "original":
                    im, mk, st, df = fn(img, mask, steps, seed)
                    nec = (st == -1).sum(); tum = (mk > 1).sum()
                    nib.save(nib.Nifti1Image(im.astype(np.float32), AFFINE), os.path.join(d, "ct.nii.gz"))
                    nib.save(nib.Nifti1Image(mk.astype(np.uint8), AFFINE), os.path.join(d, "mask.nii.gz"))
                    nib.save(nib.Nifti1Image(st.astype(np.int16), AFFINE), os.path.join(d, "state.nii.gz"))
                    summary.append(dict(tag=tag, steps=steps, seed=seed, tumor=int(tum),
                                        nec=int(nec), death=bool(df)))
                else:
                    im, mk, st, A = fn(img, mask, steps, seed)
                    nec = (st == -1).sum(); tum = (mk == 2).sum()
                    atr = int(((A < 0.8) & (np.where(mask>0, True, False)[mk.shape[0] if False else 0:0] if False else (A<0.8)&(mask>0))).sum()) if False else int((A<0.8).sum())
                    nib.save(nib.Nifti1Image(im.astype(np.float32), AFFINE), os.path.join(d, "ct.nii.gz"))
                    nib.save(nib.Nifti1Image(mk.astype(np.uint8), AFFINE), os.path.join(d, "mask.nii.gz"))
                    nib.save(nib.Nifti1Image(st.astype(np.int16), AFFINE), os.path.join(d, "state.nii.gz"))
                    nib.save(nib.Nifti1Image(A.astype(np.float32), AFFINE), os.path.join(d, "A.nii.gz"))
                    summary.append(dict(tag=tag, steps=steps, seed=seed, tumor=int(tum),
                                        nec=int(nec), atr=int(atr)))
                print(f"  [{tag} S{steps} seed{seed}] tumor={tum} nec={nec}",
                      flush=True)

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nsummary: {OUT}/summary.json")


if __name__ == "__main__":
    main()
