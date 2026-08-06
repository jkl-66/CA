"""原版 Pixel2Cancer vs 场约束改进版 — 直接对比
相同种子、相同步数、相同数据，唯一区别：是否叠加条件场
"""
import sys, os, time, random
import numpy as np
import torch
import SimpleITK as sitk
import cv2
from scipy.ndimage import distance_transform_edt, label as ndlabel, binary_closing
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, gridspec

_font = None
for fn in ['SimHei', 'Microsoft YaHei', 'Noto Sans SC']:
    try:
        font_manager.findfont(fn, fallback_to_default=False)
        _font = fn; break
    except: continue
if _font:
    matplotlib.rcParams['font.sans-serif'] = [_font, 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tumor_Synthesis"))
from cellular.cellular import update_cellular
from utils import compute_anatomy_field

DATA_DIR = "G:/JHU_CA"
OUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "output_comparison")
Organ_List = {'pancreas': [1, 2]}

class Args:
    def __init__(self, gpu=0): self.gpu = gpu

# ═══════════════════════════════════════════════════
# 原版：纯 CA，无任何场
# ═══════════════════════════════════════════════════

def grow_original(state, density_state, kernel_size, steps,
                   organ_hu_lowerbound, organ_standard_val,
                   outrange_standard_val, threshold):
    for i in range(steps + 1):
        state = update_cellular(
            state, density_state, kernel_size,
            (organ_hu_lowerbound, organ_standard_val, outrange_standard_val, threshold),
            flag=False
        ).clamp(max=(outrange_standard_val + 2))
    out = state.cpu().numpy().copy()
    out[out >= outrange_standard_val] = 0
    out[out >= threshold] = threshold
    for z in range(out.shape[0]):
        out[z] = cv2.GaussianBlur(out[z].astype(np.int16), (3, 3), 0)
    return out


def map_to_CT_original(img, tumor, density_map, threshold,
                        outrange_standard_val, organ_hu_lowerbound,
                        organ_standard_val):
    img = img.astype(np.float32)
    tumor = tumor.astype(np.float32)
    interval = (outrange_standard_val - organ_hu_lowerbound) / 3
    vessel_cond = (density_map == outrange_standard_val) & (tumor >= threshold/2)
    high_cond = (density_map == (organ_hu_lowerbound + 2*interval)) & (tumor != 0)
    img[vessel_cond] *= (organ_hu_lowerbound + interval/2) / outrange_standard_val
    img[high_cond] *= (organ_hu_lowerbound + 2*interval) / outrange_standard_val
    tv = np.random.randint(5, 15, tumor.shape, dtype=np.int16)
    tv[tumor == 0] = 0
    for z in range(tv.shape[0]):
        tv[z] = cv2.GaussianBlur(tv[z], (3, 3), 0)
    bias = np.random.uniform(1, 4)
    map_img = img * -(tumor / (threshold + bias * threshold) - 1) \
              - (1 - tumor / (threshold + 0)) * tv
    tr = map_img.copy()
    tr[tumor == 0] = 0
    for z in range(tr.shape[0]):
        tr[z] = cv2.GaussianBlur(tr[z], (3, 3), 0)
    cond = (tumor >= threshold/2) & (density_map >= (organ_hu_lowerbound + 2*interval))
    map_img[cond] = tr[cond]
    return map_img.astype(np.int16)


def generate_original(img, mask, steps, args, seed_val):
    random.seed(seed_val); np.random.seed(seed_val); torch.manual_seed(seed_val)
    organ_region = np.where(np.isin(mask, Organ_List['pancreas']))
    min_x, max_x = int(np.min(organ_region[0])), int(np.max(organ_region[0]))
    min_y, max_y = int(np.min(organ_region[1])), int(np.max(organ_region[1]))
    min_z, max_z = int(np.min(organ_region[2])), int(np.max(organ_region[2]))
    cropped_img = img[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1].copy()
    cropped_organ = mask[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1]
    select_organ = np.isin(cropped_organ, Organ_List['pancreas'])
    processed = cropped_img.copy()
    processed[~select_organ] = 160
    processed[processed > 160] = 160

    # 手动 Quantify (无连通域滤波)
    low, mid, high, ng = 100, 120, 140, 160
    density = processed.copy().astype(np.float32)
    density[~select_organ] = ng
    density[density < low] = low
    m1 = (density >= low) & (density < low + 20) & select_organ
    m2 = (density >= low + 20) & (density < low + 40) & select_organ
    m3 = (density >= low + 40) & (density < ng) & select_organ
    density[m1], density[m2], density[m3] = low, mid, high
    density[density >= ng] = ng

    processed_state = np.zeros_like(density, dtype=np.int32)
    processed_state[select_organ] = 0
    processed_state[~select_organ] = 160
    state = torch.tensor(processed_state, dtype=torch.int32).cuda(args.gpu)
    density_t = torch.tensor(density.astype(np.int32), dtype=torch.int32).cuda(args.gpu)

    # 单个种子（与原版一致）
    duct_coords = np.argwhere(compute_anatomy_field(
        cropped_img, cropped_organ, select_organ, 20, 100, 160) == 1)
    if duct_coords.size > 0 and np.random.random() < 0.6:
        sp = duct_coords[np.random.randint(len(duct_coords))]
    else:
        match = np.argwhere(select_organ)
        if match.size == 0: raise RuntimeError("")
        sp = match[np.random.choice(match.shape[0])]
    state[sp[0], sp[1], sp[2]] = 5

    tumor = grow_original(state, density_t, (3,3,3), steps, 100, 0, 160, 10)
    tumor[select_organ == 0] = 0
    img_out = map_to_CT_original(cropped_img, tumor, density, 10, 160, 100, 0)

    result_img = img.copy()
    result_img[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = img_out
    mask_tumor = np.zeros_like(mask)
    mask_tumor[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = tumor
    mask_tumor[mask_tumor > 0] = 1
    mask_tumor[mask == 0] = 0
    result_mask = mask + mask_tumor
    result_mask[result_mask > 2] = 2

    # 连通域清理
    tum_bin = (result_mask > 1).astype(np.uint8)
    lbl, nf = ndlabel(tum_bin)
    if nf > 1:
        sizes = [(lbl == i).sum() for i in range(1, nf+1)]
        result_mask[result_mask > 1] = 1
        result_mask[lbl == np.argmax(sizes) + 1] = 2

    n_final = (result_mask > 1).sum()
    return result_img, result_mask, n_final


# ═══════════════════════════════════════════════════
# 场约束版：带全部 4 个条件场
# ═══════════════════════════════════════════════════

def add_vessel_anisotropy(density, vessel_mask, select_organ):
    coords = np.argwhere(vessel_mask)
    if len(coords) < 30: return density
    from sklearn.decomposition import PCA
    pca = PCA(n_components=3)
    pca.fit(coords.astype(np.float64))
    axis = pca.components_[0]
    from scipy.spatial import cKDTree
    vdist = distance_transform_edt(~vessel_mask)
    peri = (vdist > 0) & (vdist <= 5) & select_organ
    pcoords = np.argwhere(peri)
    if len(pcoords) == 0: return density
    tree = cKDTree(coords)
    _, idxs = tree.query(pcoords, k=1)
    for i, pt in enumerate(pcoords):
        nv = coords[idxs[i]]
        off = pt.astype(np.float64) - nv.astype(np.float64)
        nrm = np.linalg.norm(off)
        if nrm < 1e-6: continue
        axial = abs(np.dot(off / nrm, axis))
        adj = int(-10 * axial + 10 * (1 - axial))
        density[pt[0], pt[1], pt[2]] = np.clip(int(density[pt[0], pt[1], pt[2]]) + adj, 100, 160)
    return density


def grow_with_fields(state, density_state, kernel_size, steps,
                     organ_hu_lowerbound, organ_standard_val,
                     outrange_standard_val, threshold, fields, args):
    for i in range(steps + 1):
        state = update_cellular(
            state, density_state, kernel_size,
            (organ_hu_lowerbound, organ_standard_val, outrange_standard_val, threshold),
            flag=False
        ).clamp(max=(outrange_standard_val + 2))

        if i > 10 and i % 5 == 0:
            s_cpu = state.cpu().numpy()
            d_cpu = density_state.cpu().numpy()
            capsule, outside = fields['capsule_zone'], fields['outside_zone']
            tum = s_cpu > 0
            if tum.any():
                vol = tum.sum() * (0.859**3)
                d_eq = 2 * (3 * vol / (4 * np.pi))**(1/3)
                if (tum & capsule).any() and d_eq >= 15.5:
                    d_cpu[capsule] = 100
                    d_cpu[outside] = 100
                    density_state.copy_(torch.tensor(d_cpu, dtype=torch.int32).cuda(args.gpu))
                    fields['capsule_zone'][:] = False

        # Φ_stroma
        if i > 30 and (i - 30) % 10 == 0:
            s_cpu = state.cpu().numpy()
            d_cpu = density_state.cpu().numpy()
            mature = (s_cpu >= 7) & fields['_select_organ']
            if mature.any():
                d_cpu[mature] = np.minimum(d_cpu[mature].astype(np.int32) + 10, 140)
                density_state.copy_(torch.tensor(d_cpu, dtype=torch.int32).cuda(args.gpu))

    out = state.cpu().numpy().copy()
    out[out >= outrange_standard_val] = 0
    out[out >= threshold] = threshold
    for z in range(out.shape[0]):
        out[z] = cv2.GaussianBlur(out[z].astype(np.int16), (3, 3), 0)
    return out


def map_to_CT_fields(img, tumor, density_map, threshold, outrange_standard_val,
                     organ_hu_lowerbound, organ_standard_val, fields):
    p_fat_mean, p_fat_std = -50, 30
    img = img.astype(np.float32); tumor = tumor.astype(np.float32)
    interval = (outrange_standard_val - organ_hu_lowerbound) / 3
    vc = (density_map == outrange_standard_val) & (tumor >= threshold/2)
    hc = (density_map == (organ_hu_lowerbound + 2*interval)) & (tumor != 0)
    img[vc] *= (organ_hu_lowerbound + interval/2) / outrange_standard_val
    img[hc] *= (organ_hu_lowerbound + 2*interval) / outrange_standard_val

    tv = np.random.randint(5, 15, tumor.shape, dtype=np.int16)
    tv[tumor == 0] = 0
    for z in range(tv.shape[0]):
        tv[z] = cv2.GaussianBlur(tv[z], (3, 3), 0)
    bias = np.random.uniform(1, 4)
    map_img = img * -(tumor / (threshold + bias * threshold) - 1) \
              - (1 - tumor / (threshold + 0)) * tv

    sz = (density_map >= 130) & (tumor > 0)
    if sz.any():
        sb = np.random.uniform(10, 20, size=sz.shape).astype(np.int16)
        for z in range(sb.shape[0]):
            sb[z] = cv2.GaussianBlur(sb[z], (3, 3), 0)
        map_img[sz] += sb[sz]

    outside = fields.get('outside_zone', np.zeros(tumor.shape, dtype=bool))
    if outside.any():
        to = (tumor > 0) & outside
        fat = np.random.normal(p_fat_mean, p_fat_std, size=to.shape).astype(np.int16)
        for z in range(fat.shape[0]):
            fat[z] = cv2.GaussianBlur(fat[z], (3, 3), 0)
        map_img[to] = fat[to]

    tr = map_img.copy(); tr[tumor==0] = 0
    for z in range(tr.shape[0]):
        tr[z] = cv2.GaussianBlur(tr[z], (3, 3), 0)
    cond = (tumor >= threshold/2) & (density_map >= (organ_hu_lowerbound + 2*interval))
    map_img[cond] = tr[cond]
    return map_img.astype(np.int16)


def generate_fields(img, mask, steps, args, seed_val):
    random.seed(seed_val); np.random.seed(seed_val); torch.manual_seed(seed_val)
    organ_region = np.where(np.isin(mask, Organ_List['pancreas']))
    min_x, max_x = int(np.min(organ_region[0])), int(np.max(organ_region[0]))
    min_y, max_y = int(np.min(organ_region[1])), int(np.max(organ_region[1]))
    min_z, max_z = int(np.min(organ_region[2])), int(np.max(organ_region[2]))
    cropped_img = img[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1].copy()
    cropped_organ = mask[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1]
    select_organ = np.isin(cropped_organ, Organ_List['pancreas'])

    # 构建所有场
    low, mid, high, ng = 100, 120, 140, 160
    density = cropped_img.copy().astype(np.float32)
    density[~select_organ] = ng
    density[density < low] = low
    m1 = (density >= low) & (density < low + 20) & select_organ
    m2 = (density >= low + 20) & (density < low + 40) & select_organ
    m3 = (density >= low + 40) & (density < ng) & select_organ
    density[m1], density[m2], density[m3] = low, mid, high
    density[density >= ng] = ng

    anatomy = compute_anatomy_field(cropped_img, cropped_organ, select_organ, 20, 100, 160)
    duct_coords = np.argwhere(anatomy == 1)
    vessel_mask = anatomy == 2
    vessel_dist = distance_transform_edt(~vessel_mask).astype(np.float32)
    inside = distance_transform_edt(select_organ.astype(np.uint8))
    outside = distance_transform_edt((~select_organ).astype(np.uint8))
    sdf = inside - outside

    # 叠加 Φ_vessel
    density[(vessel_dist > 0) & (vessel_dist <= 2) & select_organ] = high
    density[(vessel_dist > 2) & (vessel_dist <= 3) & select_organ] = mid

    # 血管各向异性
    if vessel_mask.any():
        density = add_vessel_anisotropy(density, vessel_mask, select_organ)

    # Φ_capsule
    capsule_zone = (sdf > 0) & (sdf <= 1)
    density[capsule_zone] = high
    outside_zone = (sdf < -1) & ~select_organ
    density[outside_zone] = low

    fields = {
        'capsule_zone': capsule_zone, 'outside_zone': outside_zone,
        '_select_organ': select_organ,
    }

    processed_state = np.zeros_like(density, dtype=np.int32)
    processed_state[select_organ] = 0
    processed_state[~select_organ] = 160
    state = torch.tensor(processed_state, dtype=torch.int32).cuda(args.gpu)
    density_t = torch.tensor(density.astype(np.int32), dtype=torch.int32).cuda(args.gpu)

    # 单克隆种子 (90% 导管偏置)
    if duct_coords.size > 0 and np.random.random() < 0.9:
        sp = duct_coords[np.random.randint(len(duct_coords))]
    else:
        match = np.argwhere(select_organ)
        if match.size == 0: raise RuntimeError("")
        sp = match[np.random.choice(match.shape[0])]
    state[sp[0], sp[1], sp[2]] = 5
    # 散布 2-6 vox
    for _ in range(np.random.randint(3, 8)):
        off = tuple(np.random.randint(-6, 7, 3))
        if all(abs(o) < 2 for o in off): continue
        try:
            if select_organ[sp[0]+off[0], sp[1]+off[1], sp[2]+off[2]]:
                state[sp[0]+off[0], sp[1]+off[1], sp[2]+off[2]] = 5
        except: pass

    tumor = grow_with_fields(state, density_t, (3,3,3), steps, 100, 0, 160, 10, fields, args)
    tumor[select_organ == 0] = 0
    img_out = map_to_CT_fields(cropped_img, tumor, density, 10, 160, 100, 0, fields)

    result_img = img.copy()
    result_img[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = img_out
    mask_tumor = np.zeros_like(mask)
    mask_tumor[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = tumor
    mask_tumor[mask_tumor > 0] = 1
    mask_tumor[mask == 0] = 0
    result_mask = mask + mask_tumor
    result_mask[result_mask > 2] = 2

    tum_bin = (result_mask > 1).astype(np.uint8)
    closed = binary_closing(tum_bin, structure=np.ones((3,3,3)))
    lbl, nf = ndlabel(closed)
    if nf > 1:
        sizes = [(lbl == i).sum() for i in range(1, nf+1)]
        result_mask[result_mask > 1] = 1
        result_mask[(lbl == np.argmax(sizes)+1) & (result_mask > 0)] = 2
    else:
        result_mask[result_mask > 1] = 1
        result_mask[closed > 0] = 2

    n_final = (result_mask > 1).sum()
    return result_img, result_mask, n_final


def compute_eq_diam(n_vox, spacing=0.859):
    return 2 * (3 * n_vox * spacing**3 / (4 * np.pi)) ** (1/3)


def make_comparison_figure(ct_orig, mask_orig,
                            ct_orig_result, mask_orig_result,
                            ct_field_result, mask_field_result,
                            title, out_path):
    """左右对比图: 左=原版, 右=场约束版"""
    tum_o = (mask_orig_result > 1)
    tum_f = (mask_field_result > 1)
    zs_o = np.argwhere(tum_o)
    zs_f = np.argwhere(tum_f)
    if len(zs_o) == 0 or len(zs_f) == 0:
        return
    best_z = int(np.median(np.concatenate([zs_o[:, 0], zs_f[:, 0]])))

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    for row, (ct_synth, mask_synth, label) in enumerate([
        (ct_orig_result, mask_orig_result, "原版 Pixel2Cancer"),
        (ct_field_result, mask_field_result, "场约束改进版"),
    ]):
        tum = (mask_synth > 1)
        ct_sl = ct_synth[best_z]
        p_sl = (mask_orig[best_z] > 0)
        t_sl = tum[best_z]

        # CT
        axes[row, 0].imshow(ct_sl, cmap='gray', origin='lower', vmin=-100, vmax=300)
        axes[row, 0].set_title(f'{label}\nCT (z={best_z})', fontsize=11)
        axes[row, 0].axis('off')

        # Overlay
        ov = np.zeros((*ct_sl.shape, 3), dtype=np.float32)
        g = np.clip((ct_sl + 150) / 450, 0, 1)
        ov[..., 0] = ov[..., 1] = ov[..., 2] = g
        ov[p_sl & ~t_sl, 1] = 0.45
        ov[p_sl & ~t_sl, 0] = 0.15
        ov[t_sl, 0] = 0.95
        ov[t_sl, 1] = 0.05
        axes[row, 1].imshow(ov, origin='lower')
        axes[row, 1].set_title(f'{label}\n胰腺(绿)+肿瘤(红)', fontsize=11)
        axes[row, 1].axis('off')

        # 肿瘤 mask 单独显示
        t_show = np.zeros((*ct_sl.shape, 3), dtype=np.float32)
        t_show[t_sl, 0] = 0.9
        t_show[t_sl, 1] = 0.1
        axes[row, 2].imshow(t_show, origin='lower')
        axes[row, 2].set_title(f'{label}\n肿瘤形态', fontsize=11)
        axes[row, 2].axis('off')

    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"  对比图: {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    args = Args(gpu=0)

    print("=" * 60)
    print("原版 vs 场约束版 — 直接对比")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 60)

    ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
    lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
    img = sitk.GetArrayFromImage(ct).astype(np.float32)
    mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
    if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]
    print(f"数据: CT {img.shape}, 胰腺 {(mask>0).sum()} vox")

    print("\n===== 对比实验 =====")
    print("相同种子、相同步数，唯一变量：是否叠加条件场")
    print()

    # T1: 60步小肿瘤
    seed = 42
    print("--- T1 (60步) ---")
    img_o1, mask_o1, n_o1 = generate_original(img.copy(), mask.copy(), 60, args, seed)
    img_f1, mask_f1, n_f1 = generate_fields(img.copy(), mask.copy(), 60, args, seed)
    d_o1, d_f1 = compute_eq_diam(n_o1), compute_eq_diam(n_f1)
    print(f"  原版: {n_o1:>5d}vox d={d_o1:.1f}mm")
    print(f"  场版: {n_f1:>5d}vox d={d_f1:.1f}mm")
    make_comparison_figure(img, mask, img_o1, mask_o1, img_f1, mask_f1,
                           f"T1 对比 (60步, seed={seed})  原版:{n_o1}vox 场版:{n_f1}vox",
                           os.path.join(OUT_DIR, "compare_T1.png"))

    # T2: 100步
    seed = 43
    print("\n--- T2 (100步) ---")
    img_o2, mask_o2, n_o2 = generate_original(img.copy(), mask.copy(), 100, args, seed)
    img_f2, mask_f2, n_f2 = generate_fields(img.copy(), mask.copy(), 100, args, seed)
    d_o2, d_f2 = compute_eq_diam(n_o2), compute_eq_diam(n_f2)
    print(f"  原版: {n_o2:>5d}vox d={d_o2:.1f}mm")
    print(f"  场版: {n_f2:>5d}vox d={d_f2:.1f}mm")
    make_comparison_figure(img, mask, img_o2, mask_o2, img_f2, mask_f2,
                           f"T2 对比 (100步, seed={seed})  原版:{n_o2}vox 场版:{n_f2}vox",
                           os.path.join(OUT_DIR, "compare_T2.png"))

    # T3: 200步（预期包膜突破）
    seed = 44
    print("\n--- T3 (200步) ---")
    img_o3, mask_o3, n_o3 = generate_original(img.copy(), mask.copy(), 200, args, seed)
    img_f3, mask_f3, n_f3 = generate_fields(img.copy(), mask.copy(), 200, args, seed)
    d_o3, d_f3 = compute_eq_diam(n_o3), compute_eq_diam(n_f3)
    print(f"  原版: {n_o3:>5d}vox d={d_o3:.1f}mm")
    print(f"  场版: {n_f3:>5d}vox d={d_f3:.1f}mm")
    make_comparison_figure(img, mask, img_o3, mask_o3, img_f3, mask_f3,
                           f"T3 对比 (200步, seed={seed})  原版:{n_o3}vox 场版:{n_f3}vox",
                           os.path.join(OUT_DIR, "compare_T3.png"))

    # 汇总
    print(f"\n{'='*55}")
    print("对比汇总")
    print(f"{'='*55}")
    print(f"{'场景':<10} {'原版(vox)':<12} {'原版直径':<10} {'场版(vox)':<12} {'场版直径':<10} {'差异':<10}")
    print(f"{'-'*55}")
    print(f"{'T1':<10} {n_o1:<12} {d_o1:<10.1f} {n_f1:<12} {d_f1:<10.1f} "
          f"{'场版+' if n_f1>n_o1 else '原版+'}{(abs(n_f1-n_o1)/max(n_o1,1)*100):.0f}%")
    print(f"{'T2':<10} {n_o2:<12} {d_o2:<10.1f} {n_f2:<12} {d_f2:<10.1f} "
          f"{'场版+' if n_f2>n_o2 else '原版+'}{(abs(n_f2-n_o2)/max(n_o2,1)*100):.0f}%")
    print(f"{'T3':<10} {n_o3:<12} {d_o3:<10.1f} {n_f3:<12} {d_f3:<10.1f} "
          f"{'场版+' if n_f3>n_o3 else '原版+'}{(abs(n_f3-n_o3)/max(n_o3,1)*100):.0f}%")
    print(f"\n输出: {OUT_DIR}")


if __name__ == "__main__":
    main()
