"""Pixel2Cancer 原版生成 (无缺氧凋亡, 无纹理, 原版CT映射)
对照 baseline，对比我们优化版的效果差异。
"""
import sys, os, time, random
import numpy as np
import torch
import torch.nn.functional as F
import SimpleITK as sitk
import cv2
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
OUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "output_p2c_baseline")

Organ_List = {'pancreas': [1, 2]}
Tumor_size = {'pancreas': 30}

class Args:
    def __init__(self, gpu=0):
        self.gpu = gpu


def grow_tumor_original(current_state, density_organ_state, kernel_size, steps,
                          organ_hu_lowerbound, organ_standard_val, outrange_standard_val, threshold):
    """原版 grow_tumor: 纯CA循环, 无缺氧凋亡, 无坏死"""
    for i in range(steps + 1):
        current_state = update_cellular(
            current_state, density_organ_state, kernel_size,
            (organ_hu_lowerbound, organ_standard_val, outrange_standard_val, threshold),
            flag=False
        ).clamp(max=(outrange_standard_val + 2))
    
    state = current_state.cpu().numpy().copy()
    state[state >= outrange_standard_val] = 0
    state[state >= threshold] = threshold

    # 高斯模糊 (原版后处理)
    temp = state.astype(np.int16)
    for z in range(temp.shape[0]):
        temp[z] = cv2.GaussianBlur(temp[z], (3, 3), 0)
    state = temp

    return state


def map_to_CT_original(img, tumor, density_organ_map, threshold, outrange_standard_val,
                        organ_hu_lowerbound, organ_standard_val):
    """原版 CT 映射 (来自 generate_tumors.py 的 map_to_CT_value, 无纹理)"""
    img = img.astype(np.float32)
    tumor = tumor.astype(np.float32)
    density_organ_map = density_organ_map.astype(np.float32)
    interval = (outrange_standard_val - organ_hu_lowerbound) / 3

    # 血管冲突
    vessel_condition = (density_organ_map == outrange_standard_val) & (tumor >= threshold/2)
    high_tissue_condition = (density_organ_map == (organ_hu_lowerbound + 2 * interval)) & (tumor != 0)

    img[vessel_condition] *= (organ_hu_lowerbound + interval/2) / outrange_standard_val
    img[high_tissue_condition] *= (organ_hu_lowerbound + 2 * interval) / outrange_standard_val

    # 随机肿瘤值 + blur
    tumor_value = np.random.randint(5, 15, tumor.shape, dtype=np.int16)
    tumor_value[tumor == 0] = 0
    for z in range(tumor_value.shape[0]):
        tumor_value[z] = cv2.GaussianBlur(tumor_value[z], (3, 3), 0)

    # 原版 CT 映射公式
    bias = np.random.uniform(1, 4)
    map_img = img * - (tumor / (threshold + bias * threshold) - 1) \
              - (1 - tumor / (threshold + 0)) * tumor_value

    # 后处理
    tumor_region = map_img.copy()
    tumor_region[tumor == 0] = 0
    for z in range(tumor_region.shape[0]):
        tumor_region[z] = cv2.GaussianBlur(tumor_region[z], (3, 3), 0)
    map_img[(tumor >= threshold/2) & (density_organ_map >= (organ_hu_lowerbound + 2 * interval))] = \
        tumor_region[(tumor >= threshold/2) & (density_organ_map >= (organ_hu_lowerbound + 2 * interval))]

    map_img = map_img.astype(np.int16)
    return map_img


def generate_original(img, mask, steps, kernel_size, organ_standard_val,
                       organ_hu_lowerbound, outrange_standard_val, threshold,
                       organ_name, args):
    """原版完整生成流程"""
    organ_region = np.where(np.isin(mask, Organ_List[organ_name]))
    min_x, max_x = int(np.min(organ_region[0])), int(np.max(organ_region[0]))
    min_y, max_y = int(np.min(organ_region[1])), int(np.max(organ_region[1]))
    min_z, max_z = int(np.min(organ_region[2])), int(np.max(organ_region[2]))

    cropped_organ = mask[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1]
    cropped_img = img[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1].copy()

    select_organ = np.isin(cropped_organ, Organ_List[organ_name])
    processed = cropped_img.copy()
    processed[~select_organ] = outrange_standard_val
    processed[processed > outrange_standard_val] = outrange_standard_val

    processed_organ, density_map = Quantify(
        processed, organ_hu_lowerbound, organ_standard_val, outrange_standard_val)

    # 解剖场
    interval = (outrange_standard_val - organ_hu_lowerbound) // 3
    anatomy_field = compute_anatomy_field(
        cropped_img, cropped_organ, select_organ, interval,
        organ_hu_lowerbound, outrange_standard_val)
    vessel_mask = anatomy_field == 2
    density_map[vessel_mask] = organ_hu_lowerbound + 2 * interval

    duct_coords = np.argwhere(anatomy_field == 1)

    # 初始化 state
    current_state = torch.tensor(processed_organ, dtype=torch.int32).cuda(args.gpu)
    density_state = torch.tensor(density_map, dtype=torch.int32).cuda(args.gpu)

    # 种子 (60%导管偏置, 原版多种子)
    try_time = 0
    try_max = np.random.randint(1, 10)
    while try_time < try_max:
        try_time += 1
        if duct_coords.size > 0 and np.random.random() < 0.6:
            idx = np.random.randint(len(duct_coords))
            sp = duct_coords[idx]
        else:
            match = np.argwhere(processed_organ == organ_standard_val)
            if match.size > 0:
                sp = match[np.random.choice(match.shape[0])]
            else:
                continue
        processed_organ[sp[0], sp[1], sp[2]] = threshold // 2
        current_state[sp[0], sp[1], sp[2]] = threshold // 2
        if np.random.randint(0, 3) == 0:
            for _ in range(np.random.randint(3, 10)):
                x_off = np.random.randint(-10, 10)
                y_off = np.random.randint(-10, 10)
                z_off = np.random.randint(-10, 10)
                try:
                    if processed_organ[sp[0]+x_off, sp[1]+y_off, sp[2]+z_off] == organ_standard_val:
                        processed_organ[sp[0]+x_off, sp[1]+y_off, sp[2]+z_off] = threshold // 2
                        current_state[sp[0]+x_off, sp[1]+y_off, sp[2]+z_off] = threshold // 2
                except:
                    pass

    # 原版 CA 生长 (无缺氧, 无坏死)
    print(f"    步骤={steps}...", end=" ", flush=True)
    t0 = time.time()
    tumor_out = grow_tumor_original(
        current_state, density_state, kernel_size, steps,
        organ_hu_lowerbound, organ_standard_val, outrange_standard_val, threshold)
    elapsed = time.time() - t0
    print(f"{elapsed:.1f}s, 肿瘤={(tumor_out>0).sum()}vox")

    tumor_out[select_organ == 0] = 0

    # 原版 CT 映射
    img_out = map_to_CT_original(
        cropped_img, tumor_out, density_map, threshold,
        outrange_standard_val, organ_hu_lowerbound, organ_standard_val)

    # 放回
    result_img = img.copy()
    result_img[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = img_out

    mask_tumor = np.zeros_like(mask)
    mask_tumor[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = tumor_out
    mask_tumor[mask_tumor > 0] = 1
    mask_tumor[mask == 0] = 0
    result_mask = mask + mask_tumor
    result_mask[result_mask > 2] = 2

    return result_img, result_mask, (tumor_out>0).sum()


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
    print("Pixel2Cancer 原版 Baseline (无缺氧凋亡, 无坏死, 原版CT映射)")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 60)

    ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
    lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
    img = sitk.GetArrayFromImage(ct).astype(np.float32)
    mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
    if mask.shape[0] > img.shape[0]:
        mask = mask[:img.shape[0]]
    print(f"数据: CT {img.shape}, 胰腺 {(mask>0).sum()} vox")

    # 固定步数测试
    for steps in [50, 100, 150]:
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

        print(f"\n{'='*50}")
        print(f"steps={steps}  (种子固定, 对比生长效果)")

        t0 = time.time()
        img_out, mask_out, n_tum = generate_original(
            img.copy(), mask.copy(), steps,
            kernel_size=(3, 3, 3),
            organ_standard_val=0, organ_hu_lowerbound=100,
            outrange_standard_val=160, threshold=10,
            organ_name="pancreas", args=args)
        elapsed = time.time() - t0

        print(f"  完成: {elapsed:.1f}s, 肿瘤={n_tum}vox")

        # 连通性
        from scipy.ndimage import label
        lbl_arr, nf = label((mask_out > 1).astype(np.uint8))
        sizes = [(lbl_arr == i).sum() for i in range(1, nf+1)] if nf else [0]
        print(f"  连通域: {nf}个, 最大占比={max(sizes)/n_tum*100:.1f}%" if n_tum else "")

        name = f"baseline_s{steps}"
        sitk.WriteImage(sitk.GetImageFromArray(img_out.astype(np.int16)),
                        os.path.join(OUT_DIR, f"{name}_ct.nii.gz"))
        sitk.WriteImage(sitk.GetImageFromArray(mask_out.astype(np.int16)),
                        os.path.join(OUT_DIR, f"{name}_mask.nii.gz"))
        visualize(img, mask, img_out, mask_out, f"原版 steps={steps}",
                  os.path.join(OUT_DIR, f"{name}.png"))

    print(f"\n{'='*55}")
    print(f"完成! 输出: {OUT_DIR}")


if __name__ == "__main__":
    main()
