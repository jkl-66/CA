"""Pixel2Cancer 修复版 — 解决肿瘤不连通问题
问题根因: grow_tumor 中缺氧凋亡(每3步检查)频率太高，
导致"杀死-恢复"振荡，肿瘤无法形成紧密团块。

修复:
  1. 凋亡频率: 每3步 → 每10步
  2. 缺氧阈值: 60% → 80% (>22/27)
  3. 延迟启动: 步数>20后才开始检查（让团块先长稳）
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

# 中文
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
from utils import Quantify, map_to_CT_value, get_predefined_texture, compute_anatomy_field

DATA_DIR = "G:/JHU_CA"
OUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "output_p2c_v4")

Organ_List = {'pancreas': [1, 2]}
Organ_HU = {'pancreas': [100, 160]}
Tumor_size = {'pancreas': 30}

class Args:
    def __init__(self, gpu=0):
        self.gpu = gpu


def grow_tumor_fixed(current_state, density_organ_state, kernel_size, steps,
                      organ_hu_lowerbound, organ_standard_val, outrange_standard_val,
                      threshold, density_organ_map, core_point, organ_name, args):
    """
    修复版 grow_tumor:
    - 凋亡频率: 每10步 (原版每3步)
    - 缺氧阈值: 80% (原版60%)
    - 延迟启动: 20步后开始
    - 坏死逻辑保留不变
    """
    death_flag = False

    for i in range(steps + 1):
        current_state = update_cellular(
            current_state, density_organ_state, kernel_size,
            (organ_hu_lowerbound, organ_standard_val, outrange_standard_val, threshold),
            death_flag
        ).clamp(max=(outrange_standard_val + 2))

        # ── 修复版缺氧凋亡 ──────────────────────────────────
        # 原版: 每3步, 60%阈值, 步数>3启动
        # 修复: 每10步, 80%阈值, 步数>20启动
        if i > 20 and i % 10 == 0 and current_state.is_cuda:
            tumor_mask = ((current_state >= threshold/2) &
                          (current_state < outrange_standard_val)).float()
            local_density = F.conv3d(
                tumor_mask.view(1, 1, *tumor_mask.shape),
                torch.ones(1, 1, 3, 3, 3, device=current_state.device),
                padding=1
            ).view(*tumor_mask.shape)
            # 80% = 22/27 (原版60% = 16/27)
            hypoxic_mask = (local_density > 22) & tumor_mask.bool()
            n_killed = hypoxic_mask.sum().item()
            current_state[hypoxic_mask] = -1
            if n_killed > 0:
                pass  # print(f"  步{i}: 缺氧杀死{n_killed}细胞")

    # ── 坏死阶段 (保留原版逻辑) ──
    death = np.random.randint(0, 2)
    if death == 0 and steps > Tumor_size[organ_name]:
        death_flag = True
        current_state = current_state.cpu().numpy().copy()
        current_state[current_state >= outrange_standard_val] = 0
        current_state[current_state >= threshold] = threshold
        core_arr = np.array(core_point)
        num_death = np.random.randint(1, core_arr.shape[0] + 1) if len(core_arr) > 0 else 0
        if num_death > 0:
            random_idx = np.random.choice(core_arr.shape[0], size=core_arr.shape[0], replace=False)
            death_point = core_arr[random_idx]
            current_state[death_point[:, 0], death_point[:, 1], death_point[:, 2]] = -1
            for pt in death_point:
                idx_x, idx_y, idx_z = pt
                num_expend = np.random.randint(5, 20)
                bias = steps / 10 - 2
                for _ in range(num_expend):
                    x_off = np.random.randint(-bias, bias)
                    y_off = np.random.randint(-bias, bias)
                    z_off = np.random.randint(-bias, bias)
                    try:
                        if current_state[idx_x + x_off, idx_y + y_off, idx_z + z_off] == threshold:
                            current_state[idx_x + x_off, idx_y + y_off, idx_z + z_off] = -1
                    except:
                        pass

            current_state = torch.tensor(current_state, dtype=torch.int32).cuda(args.gpu)
            for _ in range(int(steps / 7 + 1)):
                current_state = update_cellular(
                    current_state, density_organ_state, kernel_size,
                    (organ_hu_lowerbound, organ_standard_val, outrange_standard_val, threshold),
                    death_flag
                ).clamp(max=(outrange_standard_val + 2))

    state = current_state.cpu().numpy().copy() if isinstance(current_state, torch.Tensor) else current_state.copy()
    state[state >= outrange_standard_val] = 0
    state[state >= threshold] = threshold
    return state, death_flag


def generate_tumor_fixed(img, mask, texture, steps, kernel_size,
                          organ_standard_val, organ_hu_lowerbound,
                          outrange_standard_val, threshold,
                          organ_name, args):
    """完整生成流程（用修复版 grow_tumor）"""
    steps = np.random.randint(20, steps)  # 保证最小20步

    organ_region = np.where(np.isin(mask, Organ_List[organ_name]))
    min_x, max_x = int(np.min(organ_region[0])), int(np.max(organ_region[0]))
    min_y, max_y = int(np.min(organ_region[1])), int(np.max(organ_region[1]))
    min_z, max_z = int(np.min(organ_region[2])), int(np.max(organ_region[2]))

    cropped_organ = mask[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1]
    cropped_img  = img[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1].copy()

    x_len = max_x - min_x + 1
    y_len = max_y - min_y + 1
    z_len = max_z - min_z + 1

    start_x = random.randint(0, texture.shape[0] - x_len - 1)
    start_y = random.randint(0, texture.shape[1] - y_len - 1)
    start_z = random.randint(0, texture.shape[2] - z_len - 1)
    cropped_tex = texture[start_x:start_x+x_len, start_y:start_y+y_len, start_z:start_z+z_len]

    select_organ = np.isin(cropped_organ, Organ_List[organ_name])
    processed = cropped_img.copy()
    processed[~select_organ] = outrange_standard_val
    processed[processed > outrange_standard_val] = outrange_standard_val

    processed_organ, density_map = Quantify(
        processed, organ_hu_lowerbound, organ_standard_val, outrange_standard_val)

    interval = (outrange_standard_val - organ_hu_lowerbound) // 3
    anatomy_field = compute_anatomy_field(
        cropped_img, cropped_organ, select_organ, interval,
        organ_hu_lowerbound, outrange_standard_val)
    vessel_mask = anatomy_field == 2
    density_map[vessel_mask] = organ_hu_lowerbound + 2 * interval

    duct_coords = np.argwhere(anatomy_field == 1)

    current_state = torch.tensor(processed_organ, dtype=torch.int32).cuda(args.gpu)
    density_state = torch.tensor(density_map, dtype=torch.int32).cuda(args.gpu)

    # 种子初始化 (保留原版导管偏置)
    core_point = []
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
        core_point.append(sp)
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
                        core_point.append([sp[0]+x_off, sp[1]+y_off, sp[2]+z_off])
                except:
                    pass

    # 生长（修复版）
    tumor_out, death_flag = grow_tumor_fixed(
        current_state, density_state, kernel_size, steps,
        organ_hu_lowerbound, organ_standard_val, outrange_standard_val,
        threshold, density_map, core_point, organ_name, args)

    # 器官约束
    tumor_out[select_organ == 0] = 0

    # CT 映射
    img_out = map_to_CT_value(
        cropped_img, tumor_out, cropped_tex, density_map,
        threshold, outrange_standard_val, organ_hu_lowerbound,
        organ_standard_val, core_point[0] if core_point else (0, 0, 0),
        death_flag, organ_name)

    # 放回原图
    result_img = img.copy()
    result_img[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = img_out

    # mask
    mask_tumor = np.zeros_like(mask)
    mask_tumor[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = tumor_out
    mask_tumor[mask_tumor > 0] = 1
    mask_tumor[mask == 0] = 0
    result_mask = mask + mask_tumor
    result_mask[result_mask > 2] = 2

    # 连通域清理：只保留最大连通域
    from scipy.ndimage import label
    tum = (result_mask > 1).astype(np.uint8)
    lbl, nf = label(tum)
    if nf > 1:
        sizes = [(lbl == i).sum() for i in range(1, nf+1)]
        keep = np.argmax(sizes) + 1
        result_mask[result_mask > 1] = 1  # 退化为胰腺
        # 只保留最大连通域为肿瘤
        result_mask[lbl == keep] = 2

    return result_img, result_mask, steps, death_flag


def make_texture(shape=(200, 200, 200)):
    best = None
    for sa in [3, 6, 9]:
        for sb in [4, 7]:
            tex = get_predefined_texture(shape, sa, sb)
            if best is None or tex.sum() > best.sum():
                best = tex
    return best


def visualize(ct_orig, mask_orig, ct_synth, mask_synth, title, out_path, death_occurred=False):
    tumour = (mask_synth > 1)
    zs = np.argwhere(tumour)
    if len(zs) == 0:
        print("  无肿瘤")
        return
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
    axes[2].set_title(f'合成 CT（含肿瘤）', fontsize=13)
    axes[2].axis('off')

    fig.suptitle(f"{title} | 肿瘤={int(tumour.sum())}vox"
                 + (f" | 坏死触发" if death_occurred else ""),
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"  图片: {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    args = Args(gpu=0)

    print("=" * 60)
    print("Pixel2Cancer 修复版 (凋亡频率下调+缺氧阈值提高)")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 60)

    ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
    lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
    img = sitk.GetArrayFromImage(ct).astype(np.float32)
    mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
    if mask.shape[0] > img.shape[0]:
        mask = mask[:img.shape[0]]
    print(f"数据: CT {img.shape}, 胰腺 {(mask>0).sum()} vox")

    print("生成纹理...")
    t0 = time.time()
    texture = make_texture((200, 200, 200))
    print(f"  纹理: {texture.shape}, {time.time()-t0:.1f}s")

    experiments = [
        ("v4_head", "场景1 · 胰头", 42),
        ("v4_body", "场景2 · 胰体", 123),
        ("v4_tail", "场景3 · 胰尾", 789),
    ]

    for name, title, seed in experiments:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        print(f"\n{'='*55}")
        print(f"{title}  (seed={seed})")

        t0 = time.time()
        img_out, mask_out, actual_steps, death_triggered = generate_tumor_fixed(
            img.copy(), mask.copy(), texture,
            steps=200,
            kernel_size=(3, 3, 3),
            organ_standard_val=0,
            organ_hu_lowerbound=100,
            outrange_standard_val=160,
            threshold=10,
            organ_name="pancreas",
            args=args,
        )
        elapsed = time.time() - t0

        tumour = (mask_out > 1).sum()
        print(f"  完成: {elapsed:.1f}s, 实际steps={actual_steps}, "
              f"坏死={death_triggered}, 肿瘤={tumour}vox")

        # 连通性检查
        from scipy.ndimage import label as ndlabel
        lbl_arr, nf = ndlabel((mask_out > 1).astype(np.uint8))
        sizes = [(lbl_arr == i).sum() for i in range(1, nf+1)] if nf else [0]
        print(f"  连通域: {nf}个, 最大={max(sizes) if sizes else 0}vox "
              f"({max(sizes)/tumour*100:.1f}%)" if tumour else "")

        sitk.WriteImage(sitk.GetImageFromArray(img_out.astype(np.int16)),
                        os.path.join(OUT_DIR, f"{name}_ct.nii.gz"))
        sitk.WriteImage(sitk.GetImageFromArray(mask_out.astype(np.int16)),
                        os.path.join(OUT_DIR, f"{name}_mask.nii.gz"))

        vis_path = os.path.join(OUT_DIR, f"{name}.png")
        visualize(img, mask, img_out, mask_out, title, vis_path, death_triggered)

    print(f"\n{'='*55}")
    print(f"完成! 输出: {OUT_DIR}")


if __name__ == "__main__":
    main()
