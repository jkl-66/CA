"""区域响应版生成：保留原版 Pixel2Cancer 生成逻辑（不可变基线），
只替换区域计算方式与周边区域响应。

流程（与原版一致的部分）：
  1. crop 胰腺 bbox
  2. Quantify(processed, 100, 0, 160) → proc_organ, density_map
  3. 随机种子 + 原版 grow_tumor_original（CA 生长 + death）
  4. 原版 map_to_CT_value（肿瘤区纹理乘性降密度）—— 不可变

新增（区域层）：
  5. 区域计算（tumor/necrotic/atrophy/duct_dilated/vessel/peritumoral）
  6. 病例局部 CT 统计（胰腺/脂肪中位数-MAD）
  7. 周边响应：萎缩(向脂肪)、胰管扩张(液体化)、周边接触带(轻度)
  8. 可选几何形变（默认关闭）

同 seed 对照：state 与原版一致（同一 grow_tumor_original），
差异只在区域响应层。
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
from region_response import compute_region_stats, apply_region_response, build_regions
from mpd_dilation import dilate_upstream_duct
from host_response import HostResponseField
from utils import compute_anatomy_field
from sklearn.decomposition import PCA

DATA_DIR = 'G:/JHU_CA'
OUT = 'D:/code/JHU_CA/output_region_v2'
os.makedirs(OUT, exist_ok=True)
AFFINE = np.eye(4); AFFINE[0,0]=AFFINE[1,1]=0.859; AFFINE[2,2]=1.0


class _Args:
    def __init__(self): self.gpu = 0


def grow_tumor_original(current_state, density_organ_state, kernel_size, steps,
                        organ_hu_lowerbound, organ_standard_val, outrange_standard_val,
                        threshold, core_point, args):
    """MrGiovanni 官方 grow_tumor（无 hypoxia，逐行对照，不可变基线）。"""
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


def run_region_pipeline(img, mask, steps=80, seed=42, seed_override=None,
                        enable_deformation=False):
    """原版生成 + 区域响应。返回 dict。"""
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
    if seed_override is not None:
        sp = np.array(seed_override)
    else:
        sp = valid[np.random.choice(valid.shape[0])]
    core = [sp]
    state[sp[0], sp[1], sp[2]] = 5
    # 原版 CA 生长 + death（不可变）
    tumor_out, death_flag = grow_tumor_original(
        state, density_state, (3,3,3), steps, 100, 0, 160, 10, core, _Args())
    # 原版 CT 映射（不可变）
    texture = get_predefined_texture((200,200,200), 6, 4)
    D,H,W = crop_img.shape
    sy = np.random.randint(0, texture.shape[0]-D) if texture.shape[0]>D else 0
    sx = np.random.randint(0, texture.shape[1]-H) if texture.shape[1]>H else 0
    sz = np.random.randint(0, texture.shape[2]-W) if texture.shape[2]>W else 0
    texture_crop = texture[sy:sy+D, sx:sx+H, sz:sz+W]
    img_orig_map = map_to_CT_value(crop_img, tumor_out, texture_crop, density_map,
                                   10, 160, 100, 0, (0,0,0), death_flag, 'pancreas')

    # ---- 区域层 ----
    # 解剖场（导管/血管）
    anatomy = compute_anatomy_field(crop_img, crop_mask, sel, 20, 100, 160)
    duct_mask = anatomy == 1
    vessel_mask = anatomy == 2
    # 上游方向（TCIA: 头在 x 大端 → 上游 = 朝 x 小）
    pan = np.argwhere(sel)
    v = PCA(n_components=3).fit(pan).components_[0]
    upstream_dir = -v

    # 宿主响应 A（上游萎缩，与 early 流程一致）
    host = HostResponseField(crop_img.shape, sel, duct_mask,
                             np.zeros(crop_img.shape, np.uint8),
                             head_at_low_axis=False)
    st = tumor_out.copy()
    for step in range(max(1, steps // 10)):
        host.compute_H(st, np.zeros(crop_img.shape, np.int32), step)
        host.update_A()
    A = host.A

    # MPD 扩张（上游胰管）
    _, dilated, mstat = dilate_upstream_duct(
        crop_img, duct_mask, (tumor_out >= 10) & (tumor_out < 160),
        upstream_dir, sel, dilate_iter=2, fluid_hu=5.0)

    # 病例统计
    stats = compute_region_stats(crop_img, sel)
    # 区域响应（在原版 CT 映射结果上附加）
    ct_region, reason_map, hu_changes = apply_region_response(
        img_orig_map, tumor_out, A, dilated, sel, duct_mask, vessel_mask,
        stats, threshold=10, atrophy_mode='fat')

    # 可选几何形变（默认关闭；开启则对胰腺施加位移场并重采样）
    deformation = None
    if enable_deformation:
        from eval_deformation import build_deformation_and_apply
        ct_region, deformation = build_deformation_and_apply(
            ct_region, tumor_out, A, sel, upstream_dir)

    # mask
    tumor_bin = (tumor_out >= 10) & (tumor_out < 160)
    mask_tumor = np.zeros_like(mask)
    mask_tumor[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = tumor_out
    mask_tumor[mask_tumor > 0] = 1
    mask_tumor[mask == 0] = 0
    mask_out = mask + mask_tumor
    mask_out[mask_out > 2] = 2

    # 全图 CT
    ct_full = img.copy()
    ct_full[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = ct_region
    ct_full_orig = img.copy()
    ct_full_orig[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = img_orig_map

    return dict(state=tumor_out, ct_region=ct_region, ct_orig_map=img_orig_map,
                ct_full=ct_full, ct_full_orig=ct_full_orig, mask=mask_out,
                A=A, dilated=dilated, reason_map=reason_map, hu_changes=hu_changes,
                stats=stats, seed=seed, steps=steps, death_flag=death_flag,
                crop_bounds=(min_x,max_x,min_y,max_y,min_z,max_z),
                duct_mask=duct_mask, vessel_mask=vessel_mask,
                deformation=deformation)


def main():
    ct = sitk.ReadImage(f'{DATA_DIR}/nifti/PANCREAS_0001.nii.gz')
    lbl = sitk.ReadImage(f'{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz')
    img = sitk.GetArrayFromImage(ct).astype(np.float32)
    mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
    if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]

    # 胰头种子（x 大端，与早期一致）
    org = np.where(np.isin(mask, [1, 2]))
    min_x,max_x = np.min(org[0]),np.max(org[0])
    min_y,max_y = np.min(org[1]),np.max(org[1])
    min_z,max_z = np.min(org[2]),np.max(org[2])
    crop_mask = mask[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1]
    sel = np.isin(crop_mask, [1, 2])
    pan = np.argwhere(sel)
    v = PCA(n_components=3).fit(pan).components_[0]
    proj = pan @ v
    head_pool = pan[proj > np.percentile(proj, 80)]
    sp = head_pool[len(head_pool)//2]
    # seed_override 需要绝对坐标（相对 crop）
    sp_rel = (sp[0], sp[1], sp[2])

    print("=== 原版生成 + 区域响应（同 seed 对照）===")
    results = []
    for seed in [42, 7]:
        for steps in [60, 100]:
            r = run_region_pipeline(img, mask, steps=steps, seed=seed,
                                    seed_override=sp_rel)
            # 保存
            d = os.path.join(OUT, f'region_S{steps}_seed{seed}')
            os.makedirs(d, exist_ok=True)
            nib.save(nib.Nifti1Image(r['state'].astype(np.int16), AFFINE), os.path.join(d, 'state.nii.gz'))
            nib.save(nib.Nifti1Image(r['ct_full'].astype(np.float32), AFFINE), os.path.join(d, 'ct.nii.gz'))
            nib.save(nib.Nifti1Image(r['ct_full_orig'].astype(np.float32), AFFINE), os.path.join(d, 'ct_original.nii.gz'))
            nib.save(nib.Nifti1Image(r['mask'].astype(np.uint8), AFFINE), os.path.join(d, 'mask.nii.gz'))
            nib.save(nib.Nifti1Image(r['A'].astype(np.float32), AFFINE), os.path.join(d, 'A.nii.gz'))
            nib.save(nib.Nifti1Image(r['reason_map'].astype(np.uint8), AFFINE), os.path.join(d, 'reason_map.nii.gz'))
            nib.save(nib.Nifti1Image((r['dilated']*1).astype(np.uint8), AFFINE), os.path.join(d, 'dilated_duct.nii.gz'))
            # 统计
            t = int(((r['state'] >= 10) & (r['state'] < 160)).sum())
            nec = int((r['state'] == -1).sum())
            atr = int((r['reason_map'] == 3).sum())
            dd = int((r['reason_map'] == 4).sum())
            results.append(dict(seed=seed, steps=steps, tumor=t, nec=nec,
                                atrophy_appearance=atr, duct_dilated=dd,
                                hu_changes=r['hu_changes'],
                                stats={k: round(v,1) for k,v in r['stats'].items()
                                       if isinstance(v, float)}))
            print(f"seed={seed} S{steps}: tumor={t} nec={nec} atrophy_appr={atr} "
                  f"duct_dil={dd} ΔHU_atr={r['hu_changes'].get('atrophy_appearance',0):.1f} "
                  f"ΔHU_duct={r['hu_changes'].get('duct_dilated',0):.1f} "
                  f"death={r['death_flag']}")
    with open(os.path.join(OUT, 'region_summary.json'), 'w') as f:
        json.dump(results, f, indent=1)
    print(f"\n输出: {OUT}/")


if __name__ == '__main__':
    main()
