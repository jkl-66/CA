"""Pixel2Cancer 条件场 v2 — 基于文献校准参数
文献依据: docs/condition_fields_calibration.md

关键变更（vs v1）:
  1. 种子数量 = 1 (单克隆起源, Yachida 2010)
  2. Φ_duct: 偏置90%, 散布2-6vox
  3. Φ_vessel: 不可生长区1-2vox, 周围区1vox, 轴向/径向比记作TODO
  4. Φ_capsule: 包膜区1vox, 突破阈值>1.5cm(15-20vox), 胰外CT=-50±30HU
"""
import sys, os, time, random
import numpy as np
import torch
import SimpleITK as sitk
import cv2
from scipy.ndimage import distance_transform_edt, label as ndlabel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from skimage.measure import label, regionprops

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
OUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "output_fields_v2")

Organ_List = {'pancreas': [1, 2]}

# ── 文献校准参数 ──────────────────────────────────────────────
PARAMS = {
    # Φ_duct
    'duct_bias': 0.90,           # Hruban 2000: >90% PDAC 导管起源
    'seed_spread_min': 2,        # Hruban 2001: PanIN 分布 2-5mm ≈ 2-6 vox
    'seed_spread_max': 6,
    # Φ_vessel
    'vessel_nowall': 2,          # Li 1998: 动脉壁 ~0.6mm, 取1-2vox
    'vessel_peri': 1,            # 外膜 ~0.2mm, 取1vox
    'vessel_axial_growth': None, # TODO: 2:1 需改CUDA内核
    # Φ_capsule
    'capsule_width': 1,          # Sakamoto 2000: 包膜 ~0.8mm ≈ 1vox
    'breakthrough_diam': 18,     # Provenzano 2008: >1.5cm ≈ 18vox @0.86mm
    # CT mapping
    'fat_ct_mean': -50,          # 标准CT: 脂肪 -50±30 HU
    'fat_ct_std': 30,
    # Hypoxia (参考 Thomlinson & Gray 1955)
    'hypoxia_freq': 15,          # 每15步检查
    'hypoxia_threshold': 22,     # 80% (>22/27)
    'hypoxia_delay': 30,         # 30步后才启动
    # Seed
    'n_seeds': 1,                # Yachida 2010: 单克隆起源
}

class Args:
    def __init__(self, gpu=0): self.gpu = gpu


def compute_fields(cropped_ct, cropped_mask, select_organ,
                    organ_hu_lowerbound, outrange_standard_val):
    """计算三个条件场, 使用文献校准参数"""
    p = PARAMS
    interval = (outrange_standard_val - organ_hu_lowerbound) // 3
    low  = organ_hu_lowerbound                # 100
    mid  = organ_hu_lowerbound + interval     # 120
    high = organ_hu_lowerbound + 2*interval   # 140
    ng   = outrange_standard_val              # 160

    # 基础解剖场
    anatomy = compute_anatomy_field(
        cropped_ct, cropped_mask, select_organ, interval,
        organ_hu_lowerbound, outrange_standard_val)

    # Φ_duct
    duct_coords = np.argwhere(anatomy == 1)

    # Φ_vessel
    vessel_mask = anatomy == 2
    vessel_dist = distance_transform_edt(~vessel_mask).astype(np.float32)

    # Φ_capsule: SDF
    inside = distance_transform_edt(select_organ.astype(np.uint8))
    outside = distance_transform_edt((~select_organ).astype(np.uint8))
    pancreas_sdf = inside - outside

    # 构建 density_map
    processed = cropped_ct.copy()
    processed[~select_organ] = outrange_standard_val
    processed[processed > outrange_standard_val] = outrange_standard_val

    # 手动 Quantify (避免连通域滤波改变器官形状)
    density = processed.copy().astype(np.float32)
    density[density < organ_hu_lowerbound] = organ_hu_lowerbound
    mask_low  = (density >= low) & (density < low + interval)
    mask_mid  = (density >= low + interval) & (density < low + 2*interval)
    mask_high = (density >= low + 2*interval) & (density < ng)
    density[~select_organ] = ng
    density[mask_low]  = low
    density[mask_mid]  = mid
    density[mask_high] = high
    density[density >= ng] = ng
    density = density.astype(np.int32)

    # 叠加 Φ_vessel: 不可生长区 1-2vox
    vessel_nowall = (vessel_dist > 0) & (vessel_dist <= p['vessel_nowall']) & select_organ
    density[vessel_nowall] = high

    # 叠加 Φ_vessel: 外膜周围 1vox
    vessel_peri = (vessel_dist > p['vessel_nowall']) & \
                  (vessel_dist <= p['vessel_nowall'] + p['vessel_peri']) & select_organ
    density[vessel_peri] = mid

    # 叠加 Φ_capsule: 包膜区 1vox, 高阻力
    capsule_zone = (pancreas_sdf > 0) & (pancreas_sdf <= p['capsule_width'])
    density[capsule_zone] = high

    # 胰腺外部: 低阻力 (等待突破)
    outside_zone = (pancreas_sdf < -p['capsule_width']) & ~select_organ
    density[outside_zone] = low

    return {
        'density': density,
        'duct_coords': duct_coords,
        'vessel_mask': vessel_mask,
        'vessel_dist': vessel_dist,
        'pancreas_sdf': pancreas_sdf,
        'capsule_zone': capsule_zone,
        'outside_zone': outside_zone,
    }


def check_breakthrough(state_np, fields, density_np):
    """包膜突破检测: 肿瘤直径 > 阈值 且 接触包膜"""
    p = PARAMS
    capsule = fields['capsule_zone']
    outside = fields['outside_zone']

    # 计算肿瘤直径 (用 bounding box 对角线/2 近似)
    tum = state_np > 0
    if not tum.any():
        return False, 0, 0.0

    zs, ys, xs = np.where(tum)
    diam = np.sqrt((zs.max() - zs.min())**2 +
                   (ys.max() - ys.min())**2 +
                   (xs.max() - xs.min())**2) * 0.86  # mm

    # 接触包膜?
    contact = tum & capsule
    if contact.any() and diam >= p['breakthrough_diam']:
        density_np[capsule] = 100
        density_np[outside] = 100
        return True, contact.sum(), diam

    return False, 0, diam


def grow_with_fields(state, density_state, kernel_size, steps,
                     organ_hu_lowerbound, organ_standard_val,
                     outrange_standard_val, threshold, fields, args):
    """CA 生长 + 包膜突破检测 + 低频缺氧凋亡"""
    p = PARAMS

    for i in range(steps + 1):
        state = update_cellular(
            state, density_state, kernel_size,
            (organ_hu_lowerbound, organ_standard_val, outrange_standard_val, threshold),
            flag=False
        ).clamp(max=(outrange_standard_val + 2))

        # 包膜突破检测 (每5步)
        if i > 10 and i % 5 == 0:
            s_cpu = state.cpu().numpy()
            d_cpu = density_state.cpu().numpy()
            broke, n, diam = check_breakthrough(s_cpu, fields, d_cpu)
            if broke:
                density_state.copy_(torch.tensor(d_cpu, dtype=torch.int32).cuda(args.gpu))
                fields['capsule_zone'][:] = False

        # 低频缺氧凋亡
        if i > p['hypoxia_delay'] and i % p['hypoxia_freq'] == 0:
            tumor_mask = ((state >= threshold // 2) &
                          (state < outrange_standard_val)).float()
            if tumor_mask.sum() > 0:
                import torch.nn.functional as F
                local_density = F.conv3d(
                    tumor_mask.view(1, 1, *tumor_mask.shape),
                    torch.ones(1, 1, 3, 3, 3, device=state.device),
                    padding=1
                ).view(*tumor_mask.shape)
                hypoxic = (local_density > p['hypoxia_threshold']) & tumor_mask.bool()
                state[hypoxic] = -1

    out = state.cpu().numpy().copy()
    out[out >= outrange_standard_val] = 0
    out[out >= threshold] = threshold
    for z in range(out.shape[0]):
        out[z] = cv2.GaussianBlur(out[z].astype(np.int16), (3, 3), 0)
    return out


def map_to_ct(img, tumor, density_map, threshold, outrange_standard_val,
              organ_hu_lowerbound, organ_standard_val, fields):
    """原版乘性衰减 + 胰外脂肪CT映射 (-50±30HU)"""
    import cv2
    p = PARAMS
    img = img.astype(np.float32)
    tumor = tumor.astype(np.float32)
    interval = (outrange_standard_val - organ_hu_lowerbound) / 3

    # 血管/高密度冲突处理
    vessel_cond = (density_map == outrange_standard_val) & (tumor >= threshold/2)
    high_cond = (density_map == (organ_hu_lowerbound + 2*interval)) & (tumor != 0)
    img[vessel_cond] *= (organ_hu_lowerbound + interval/2) / outrange_standard_val
    img[high_cond] *= (organ_hu_lowerbound + 2*interval) / outrange_standard_val

    # per-voxel 随机纹理
    tv = np.random.randint(5, 15, tumor.shape, dtype=np.int16)
    tv[tumor == 0] = 0
    for z in range(tv.shape[0]):
        tv[z] = cv2.GaussianBlur(tv[z], (3, 3), 0)

    # 乘性衰减
    bias = np.random.uniform(1, 4)
    map_img = img * -(tumor / (threshold + bias * threshold) - 1) \
              - (1 - tumor / (threshold + 0)) * tv

    # 胰外肿瘤: 脂肪 CT 值 (文献: -50 ± 30 HU)
    outside = fields.get('outside_zone', np.zeros(tumor.shape, dtype=bool))
    if outside.any():
        tum_out = (tumor > 0) & outside
        fat = np.random.normal(p['fat_ct_mean'], p['fat_ct_std'],
                               size=tum_out.shape).astype(np.int16)
        for z in range(fat.shape[0]):
            fat[z] = cv2.GaussianBlur(fat[z], (3, 3), 0)
        map_img[tum_out] = fat[tum_out]

    # 后处理
    tr = map_img.copy()
    tr[tumor == 0] = 0
    for z in range(tr.shape[0]):
        tr[z] = cv2.GaussianBlur(tr[z], (3, 3), 0)
    cond = (tumor >= threshold/2) & (density_map >= (organ_hu_lowerbound + 2*interval))
    map_img[cond] = tr[cond]

    return map_img.astype(np.int16)


def generate(img, mask, steps, args, seed_override=None):
    """完整流程: 单克隆种子 + 文献校准场"""
    p = PARAMS
    organ_region = np.where(np.isin(mask, Organ_List['pancreas']))
    min_x, max_x = int(np.min(organ_region[0])), int(np.max(organ_region[0]))
    min_y, max_y = int(np.min(organ_region[1])), int(np.max(organ_region[1]))
    min_z, max_z = int(np.min(organ_region[2])), int(np.max(organ_region[2]))

    cropped_organ = mask[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1]
    cropped_img  = img[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1].copy()
    select_organ = np.isin(cropped_organ, Organ_List['pancreas'])

    # 计算条件场
    fields = compute_fields(cropped_img, cropped_organ, select_organ,
                            100, 160)
    density_map = fields['density']
    duct_coords = fields['duct_coords']

    # 初始化 state
    processed = np.zeros_like(density_map, dtype=np.int32)
    processed[select_organ] = 0
    processed[~select_organ] = 160

    current_state = torch.tensor(processed, dtype=torch.int32).cuda(args.gpu)
    density_state = torch.tensor(density_map.copy(), dtype=torch.int32).cuda(args.gpu)

    # ── 单克隆种子 (Yachida 2010) ──
    # 只有 1 个种子! 不是 randint(1,9)
    if duct_coords.size > 0 and np.random.random() < p['duct_bias']:
        idx = np.random.randint(len(duct_coords))
        sp = duct_coords[idx]
    else:
        match = np.argwhere(select_organ)
        if match.size == 0:
            raise RuntimeError("No valid seed position")
        sp = match[np.random.choice(match.shape[0])]

    # 种子点初始化
    processed[sp[0], sp[1], sp[2]] = 5
    current_state[sp[0], sp[1], sp[2]] = 5

    # 种子周围散布 (文献: PanIN 分布半径 2-6 voxels)
    n_spread = np.random.randint(3, 8)
    for _ in range(n_spread):
        off = (np.random.randint(-p['seed_spread_max'], p['seed_spread_max']+1),
               np.random.randint(-p['seed_spread_max'], p['seed_spread_max']+1),
               np.random.randint(-p['seed_spread_max'], p['seed_spread_max']+1))
        if abs(off[0]) < p['seed_spread_min'] and \
           abs(off[1]) < p['seed_spread_min'] and \
           abs(off[2]) < p['seed_spread_min']:
            continue  # 不要太靠近中心种子
        try:
            sz, sy, sx = sp[0]+off[0], sp[1]+off[1], sp[2]+off[2]
            if select_organ[sz, sy, sx]:
                processed[sz, sy, sx] = 5
                current_state[sz, sy, sx] = 5
        except IndexError:
            pass

    # CA 生长
    print(f"    生长 {steps} 步 (种子=1, 导管偏置={p['duct_bias']:.0%})...",
          end=" ", flush=True)
    t0 = time.time()
    tumor_out = grow_with_fields(
        current_state, density_state, (3, 3, 3), steps,
        100, 0, 160, 10, fields, args)
    elapsed = time.time() - t0
    n_tum = (tumor_out > 0).sum()
    print(f"{elapsed:.1f}s, 肿瘤={n_tum}vox")

    tumor_out[select_organ == 0] = 0

    # CT 映射
    density_np = density_map.copy()
    img_out = map_to_ct(cropped_img, tumor_out, density_np,
                        10, 160, 100, 0, fields)

    # 输出
    result_img = img.copy()
    result_img[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = img_out

    mask_tumor = np.zeros_like(mask)
    mask_tumor[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = tumor_out
    mask_tumor[mask_tumor > 0] = 1
    mask_tumor[mask == 0] = 0
    result_mask = mask + mask_tumor
    result_mask[result_mask > 2] = 2

    # 连通域清理
    tum = (result_mask > 1).astype(np.uint8)
    lbl, nf = ndlabel(tum)
    if nf > 1:
        sizes = [(lbl == i).sum() for i in range(1, nf+1)]
        result_mask[result_mask > 1] = 1
        result_mask[lbl == np.argmax(sizes) + 1] = 2

    return result_img, result_mask, n_tum, elapsed


def visualize(ct_orig, mask_orig, ct_synth, mask_synth, title, out_path):
    tumour = (mask_synth > 1)
    zs = np.argwhere(tumour)
    if len(zs) == 0: return
    best_z = int(np.median(zs[:, 0]))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(ct_orig[best_z], cmap='gray', origin='lower',
                   vmin=-100, vmax=300)
    axes[0].set_title(f'原始 CT (z={best_z})', fontsize=13)
    axes[0].axis('off')

    p_slc = (mask_orig[best_z] > 0)
    t_slc = tumour[best_z]
    overlay = np.zeros((*ct_orig[best_z].shape, 3), dtype=np.float32)
    g = np.clip((ct_orig[best_z] + 150) / 450, 0, 1)
    overlay[..., 0] = overlay[..., 1] = overlay[..., 2] = g
    overlay[p_slc & ~t_slc, 1] = 0.45
    overlay[p_slc & ~t_slc, 0] = 0.15
    overlay[t_slc, 0] = 0.95
    overlay[t_slc, 1] = 0.05
    axes[1].imshow(overlay, origin='lower')
    axes[1].set_title('胰腺(绿) + 肿瘤(红)', fontsize=13)
    axes[1].axis('off')

    axes[2].imshow(ct_synth[best_z], cmap='gray', origin='lower',
                   vmin=-100, vmax=300)
    axes[2].set_title(f'合成 CT', fontsize=13)
    axes[2].axis('off')

    fig.suptitle(f"{title} | 肿瘤={int(tumour.sum())}vox",
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"  图片: {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    args = Args(gpu=0)

    print("=" * 60)
    print("条件场 v2 -- 文献校准参数")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"种子=1, 导管偏置={PARAMS['duct_bias']:.0%}, "
          f"包膜突破阈值={PARAMS['breakthrough_diam']*0.86:.1f}mm")
    print("=" * 60)

    ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
    lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
    img = sitk.GetArrayFromImage(ct).astype(np.float32)
    mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
    if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]
    print(f"数据: CT {img.shape}, 胰腺 {(mask>0).sum()} vox")

    # T1/T2/T3 对应不同 steps
    experiments = [
        ("v2_T1", "T1期 (≤2cm, 局限于胰腺)",  42, 60),
        ("v2_T2", "T2期 (>2cm, 局限于胰腺)",  43, 100),
        ("v2_T3", "T3期 (包膜突破+脂肪浸润)",  44, 200),
    ]

    for name, title, seed, steps in experiments:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        print(f"\n{'='*50}")
        print(f"{title}  steps={steps}")

        img_out, mask_out, n_tum, elapsed = generate(
            img.copy(), mask.copy(), steps, args)

        # 连通性 & 分期验证
        lbl_arr, nf = ndlabel((mask_out > 1).astype(np.uint8))
        sizes = [(lbl_arr == i).sum() for i in range(1, nf+1)] if nf else [0]
        zs, ys, xs = np.where(mask_out > 1)
        diam_mm = (np.sqrt((zs.max()-zs.min())**2 +
                           (ys.max()-ys.min())**2 +
                           (xs.max()-xs.min())**2) * 0.86) if len(zs) else 0

        print(f"  完成: {elapsed:.1f}s, 肿瘤={n_tum}vox, "
              f"直径≈{diam_mm:.1f}mm")
        print(f"  连通域: {nf}个, "
              f"最大占比={max(sizes)/n_tum*100:.1f}%" if n_tum else "")

        sitk.WriteImage(sitk.GetImageFromArray(img_out.astype(np.int16)),
                        os.path.join(OUT_DIR, f"{name}_ct.nii.gz"))
        sitk.WriteImage(sitk.GetImageFromArray(mask_out.astype(np.int16)),
                        os.path.join(OUT_DIR, f"{name}_mask.nii.gz"))
        visualize(img, mask, img_out, mask_out, f"{title} d={diam_mm:.0f}mm",
                  os.path.join(OUT_DIR, f"{name}.png"))

    print(f"\n{'='*55}")
    print(f"完成! 输出: {OUT_DIR}")
    print(f"参数文档: docs/condition_fields_calibration.md")


if __name__ == "__main__":
    main()
