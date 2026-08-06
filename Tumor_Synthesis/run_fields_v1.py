"""Pixel2Cancer 条件场改进版
改造 3 个场: Φ_duct(导管) + Φ_vessel(血管) + Φ_capsule(包膜)
基于原版乘性衰减 CT 映射 + per-voxel 随机纹理
"""
import sys, os, time, random
import numpy as np
import torch
import SimpleITK as sitk
import cv2
from scipy.ndimage import distance_transform_edt, label
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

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
from utils import Quantify, compute_anatomy_field

DATA_DIR = "G:/JHU_CA"
OUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "output_fields_v1")

Organ_List = {'pancreas': [1, 2]}
class Args:
    def __init__(self, gpu=0): self.gpu = gpu


def compute_condition_fields(cropped_ct, cropped_mask, select_organ,
                              organ_hu_lowerbound, outrange_standard_val):
    """
    计算三个条件场, 返回修改后的 density_map 和辅助数据。
    
    场设计:
      Φ_duct:   80%种子偏置导管区域 (HU 10-60 + 管状结构)
      Φ_vessel: 血管本体=不可生长; 血管周围3mm=低概率(30%);
                沿血管轴向=中等概率(50%) — 模拟包绕
      Φ_capsule:胰腺内部=正常; 包膜区(|SDF|<2mm)=高阻力;
                突破后: 外部(SDF<-2mm)=低阻力(脂肪快速生长)
    """
    interval = (outrange_standard_val - organ_hu_lowerbound) // 3
    low_density  = organ_hu_lowerbound                 # 100: 低阻力
    mid_density  = organ_hu_lowerbound + interval      # 120: 中阻力
    high_density = organ_hu_lowerbound + 2 * interval  # 140: 高阻力
    no_grow      = outrange_standard_val               # 160: 不可生长

    # ── 基础解剖场 ──
    anatomy = compute_anatomy_field(
        cropped_ct, cropped_mask, select_organ, interval,
        organ_hu_lowerbound, outrange_standard_val)

    # ── Φ_duct: 导管坐标 ──
    duct_coords = np.argwhere(anatomy == 1)
    
    # ── Φ_vessel: 血管及周边 ──
    vessel_mask = (anatomy == 2)
    # 血管内腔: distance=0 (不可生长, 已在density_map中)
    # 血管周围 0~3mm: medium阻力
    vessel_dist = distance_transform_edt(~vessel_mask).astype(np.float32)
    perivascular = (vessel_dist > 0) & (vessel_dist <= 3) & select_organ

    # ── Φ_capsule: 包膜 SDF ──
    # SDF > 0 = 胰腺内部, SDF < 0 = 胰腺外部
    inside = distance_transform_edt(select_organ.astype(np.uint8))
    outside = distance_transform_edt((~select_organ).astype(np.uint8))
    pancreas_sdf = inside - outside  # 正=内, 负=外
    
    capsule_zone = (np.abs(pancreas_sdf) <= 2) & select_organ  # 包膜区 0~2mm
    outside_zone = (pancreas_sdf < -2)  # 胰腺外部 >2mm

    # ── 构建初始 density_map ──
    # 从 CT 值 Quantify 得到基础密度
    processed = cropped_ct.copy()
    processed[~select_organ] = outrange_standard_val
    processed[processed > outrange_standard_val] = outrange_standard_val
    processed_organ, density_map = Quantify(
        processed, organ_hu_lowerbound, 0, outrange_standard_val)

    # 叠加血管场
    density_map[vessel_mask] = high_density      # 血管本身: 高阻力
    density_map[perivascular] = mid_density       # 血管周围: 中阻力

    # 叠加包膜场 (初始: 包膜=高阻力, 外部=低阻力)
    # 注意优先级: 包膜区覆盖血管周围区 (包膜约束更强)
    density_map[capsule_zone] = high_density      # 包膜: 难突破
    # 外部区域初始 = 低阻力 (但CA不生长到外部, 等突破后才激活)
    density_map[outside_zone] = low_density       # 胰外脂肪: 易生长

    return {
        'density_map': density_map,
        'duct_coords': duct_coords,
        'vessel_mask': vessel_mask,
        'vessel_dist': vessel_dist,
        'pancreas_sdf': pancreas_sdf,
        'capsule_zone': capsule_zone,
        'outside_zone': outside_zone,
        'anatomy': anatomy,
    }


def capsule_breakthrough_check(state_np, fields, density_map_np):
    """
    包膜突破检测: 
    如果肿瘤细胞接触到包膜区, 将包膜区 density 降为中阻力。
    如果肿瘤细胞已进入外部, 外部 density 保持低阻力。
    """
    capsule = fields['capsule_zone']
    outside = fields['outside_zone']
    
    tumor_in_capsule = (state_np > 0) & capsule
    if tumor_in_capsule.any():
        n_contact = tumor_in_capsule.sum()
        # 包膜区降为低阻力 (突破)
        density_map_np[capsule] = 100  # low_density
        # 外部也设为低阻力 (肿瘤已突破, 可进入脂肪)
        density_map_np[outside] = 100
        return True, n_contact
    return False, 0


def grow_with_fields(current_state, density_state, kernel_size, steps,
                     organ_hu_lowerbound, organ_standard_val,
                     outrange_standard_val, threshold, fields, args):
    """
    CA 生长 + 每步检查包膜突破。
    在 CPU 上每 5 步检查一次 state, 动态修改 density_map。
    """
    for i in range(steps + 1):
        current_state = update_cellular(
            current_state, density_state, kernel_size,
            (organ_hu_lowerbound, organ_standard_val, outrange_standard_val, threshold),
            flag=False
        ).clamp(max=(outrange_standard_val + 2))

        # 每 5 步检查包膜突破
        if i > 10 and i % 5 == 0:
            state_cpu = current_state.cpu().numpy()
            density_cpu = density_state.cpu().numpy()
            broke, n = capsule_breakthrough_check(state_cpu, fields, density_cpu)
            if broke:
                density_state.copy_(torch.tensor(density_cpu, dtype=torch.int32).cuda(args.gpu))
                # 只触发一次
                fields['capsule_zone'][:] = False  # 标记已突破

    state = current_state.cpu().numpy().copy()
    state[state >= outrange_standard_val] = 0
    state[state >= threshold] = threshold

    temp = state.astype(np.int16)
    for z in range(temp.shape[0]):
        temp[z] = cv2.GaussianBlur(temp[z], (3, 3), 0)
    state = temp
    return state


def map_to_CT_original(img, tumor, density_organ_map, threshold,
                        outrange_standard_val, organ_hu_lowerbound,
                        organ_standard_val, fields):
    """原版乘性衰减 CT 映射 + 包膜外脂肪处理"""
    img = img.astype(np.float32)
    tumor = tumor.astype(np.float32)
    interval = (outrange_standard_val - organ_hu_lowerbound) / 3

    # 血管冲突 (原版)
    vessel_cond = (density_organ_map == outrange_standard_val) & (tumor >= threshold/2)
    high_tissue_cond = (density_organ_map == (organ_hu_lowerbound + 2*interval)) & (tumor != 0)
    img[vessel_cond] *= (organ_hu_lowerbound + interval/2) / outrange_standard_val
    img[high_tissue_cond] *= (organ_hu_lowerbound + 2*interval) / outrange_standard_val

    # per-voxel 随机纹理 (原版方式)
    tumor_value = np.random.randint(5, 15, tumor.shape, dtype=np.int16)
    tumor_value[tumor == 0] = 0
    kernel = (3, 3)
    for z in range(tumor_value.shape[0]):
        tumor_value[z] = cv2.GaussianBlur(tumor_value[z], kernel, 0)

    # 原版乘性衰减公式
    bias = np.random.uniform(1, 4)
    map_img = img * -(tumor / (threshold + bias * threshold) - 1) \
              - (1 - tumor / (threshold + 0)) * tumor_value

    # 包膜外肿瘤: 使用脂肪 CT 值
    outside = fields.get('outside_zone', np.zeros(tumor.shape, dtype=bool))
    if outside.any():
        tumor_outside = (tumor > 0) & outside
        # 脂肪 HU 范围 -80 ~ -20
        fat_val = np.random.randint(-80, -20, size=tumor_outside.shape, dtype=np.int16)
        for z in range(fat_val.shape[0]):
            fat_val[z] = cv2.GaussianBlur(fat_val[z], (3, 3), 0)
        map_img[tumor_outside] = fat_val[tumor_outside]

    # 后处理
    tumor_region = map_img.copy()
    tumor_region[tumor == 0] = 0
    for z in range(tumor_region.shape[0]):
        tumor_region[z] = cv2.GaussianBlur(tumor_region[z], kernel, 0)
    cond = (tumor >= threshold/2) & (density_organ_map >= (organ_hu_lowerbound + 2*interval))
    map_img[cond] = tumor_region[cond]

    map_img = map_img.astype(np.int16)
    return map_img


def generate(img, mask, steps, args):
    """完整流程"""
    organ_region = np.where(np.isin(mask, Organ_List['pancreas']))
    min_x, max_x = int(np.min(organ_region[0])), int(np.max(organ_region[0]))
    min_y, max_y = int(np.min(organ_region[1])), int(np.max(organ_region[1]))
    min_z, max_z = int(np.min(organ_region[2])), int(np.max(organ_region[2]))

    cropped_organ = mask[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1]
    cropped_img  = img[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1].copy()
    select_organ = np.isin(cropped_organ, Organ_List['pancreas'])

    # ── 计算条件场 ──
    fields = compute_condition_fields(
        cropped_img, cropped_organ, select_organ,
        organ_hu_lowerbound=100, outrange_standard_val=160)
    density_map = fields['density_map']
    duct_coords = fields['duct_coords']

    # ── 种子初始化 (80% 导管偏置) ──
    processed_organ = np.zeros_like(density_map, dtype=np.int32)
    processed_organ[select_organ] = 0          # 胰腺内部 = 可生长
    processed_organ[~select_organ] = 160       # 外部 = 不可生长

    current_state = torch.tensor(processed_organ, dtype=torch.int32).cuda(args.gpu)
    density_state = torch.tensor(density_map.copy(), dtype=torch.int32).cuda(args.gpu)

    try_max = np.random.randint(1, 10)
    for _ in range(try_max):
        if duct_coords.size > 0 and np.random.random() < 0.8:
            idx = np.random.randint(len(duct_coords))
            sp = duct_coords[idx]
        else:
            match = np.argwhere(select_organ)
            if match.size == 0: continue
            sp = match[np.random.choice(match.shape[0])]
        processed_organ[sp[0], sp[1], sp[2]] = 5
        current_state[sp[0], sp[1], sp[2]] = 5
        # 种子邻域扩展
        if np.random.randint(0, 3) == 0:
            for _ in range(np.random.randint(3, 10)):
                off = tuple(np.random.randint(-10, 10, 3))
                try:
                    if select_organ[sp[0]+off[0], sp[1]+off[1], sp[2]+off[2]]:
                        processed_organ[sp[0]+off[0], sp[1]+off[1], sp[2]+off[2]] = 5
                        current_state[sp[0]+off[0], sp[1]+off[1], sp[2]+off[2]] = 5
                except: pass

    # ── CA 生长 (含包膜突破检测) ──
    print(f"    生长 {steps} 步...", end=" ", flush=True)
    t0 = time.time()
    tumor_out = grow_with_fields(
        current_state, density_state, (3, 3, 3), steps,
        100, 0, 160, 10, fields, args)
    elapsed = time.time() - t0
    print(f"{elapsed:.1f}s, 肿瘤={(tumor_out>0).sum()}vox")

    tumor_out[select_organ == 0] = 0

    # ── CT 映射 ──
    density_np = density_map.copy()
    img_out = map_to_CT_original(
        cropped_img, tumor_out, density_np,
        10, 160, 100, 0, fields)

    # ── 输出 ──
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
    lbl_arr, nf = label(tum)
    if nf > 1:
        sizes = [(lbl_arr == i).sum() for i in range(1, nf+1)]
        keep = np.argmax(sizes) + 1
        result_mask[result_mask > 1] = 1
        result_mask[lbl_arr == keep] = 2

    return result_img, result_mask, fields


def visualize(ct_orig, mask_orig, ct_synth, mask_synth, title, out_path):
    tumour = (mask_synth > 1)
    zs = np.argwhere(tumour)
    if len(zs) == 0: return
    best_z = int(np.median(zs[:, 0]))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(ct_orig[best_z], cmap='gray', origin='lower', vmin=-100, vmax=300)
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

    axes[2].imshow(ct_synth[best_z], cmap='gray', origin='lower', vmin=-100, vmax=300)
    axes[2].set_title(f'合成 CT', fontsize=13)
    axes[2].axis('off')

    fig.suptitle(f"{title} | 肿瘤={int(tumour.sum())}vox", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"  图片: {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    args = Args(gpu=0)

    print("=" * 60)
    print("条件场改进版 v1: Phi_duct(80%) + Phi_vessel(周边) + Phi_capsule(突破)")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 60)

    ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
    lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
    img = sitk.GetArrayFromImage(ct).astype(np.float32)
    mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
    if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]
    print(f"数据: CT {img.shape}, 胰腺 {(mask>0).sum()} vox")

    experiments = [
        ("f1_head", "场景1 胰头", 42, 80),
        ("f1_body", "场景2 胰体", 123, 100),
        ("f1_tail", "场景3 胰尾(包膜突破)", 789, 150),
    ]

    for name, title, seed, steps in experiments:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        print(f"\n{'='*50}")
        print(f"{title}  steps={steps}")

        t0 = time.time()
        img_out, mask_out, fields = generate(img.copy(), mask.copy(), steps, args)
        elapsed = time.time() - t0

        tumour = (mask_out > 1).sum()
        print(f"  完成: {elapsed:.1f}s, 肿瘤={tumour}vox")

        # 连通性
        lbl_arr, nf = label((mask_out > 1).astype(np.uint8))
        sizes = [(lbl_arr == i).sum() for i in range(1, nf+1)] if nf else [0]
        print(f"  连通域: {nf}个, 最大={max(sizes)/tumour*100:.1f}%" if tumour else "")

        sitk.WriteImage(sitk.GetImageFromArray(img_out.astype(np.int16)),
                        os.path.join(OUT_DIR, f"{name}_ct.nii.gz"))
        sitk.WriteImage(sitk.GetImageFromArray(mask_out.astype(np.int16)),
                        os.path.join(OUT_DIR, f"{name}_mask.nii.gz"))
        visualize(img, mask, img_out, mask_out, title,
                  os.path.join(OUT_DIR, f"{name}.png"))

    print(f"\n{'='*55}")
    print(f"完成! 输出: {OUT_DIR}")


if __name__ == "__main__":
    main()
