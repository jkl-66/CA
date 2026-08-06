"""Pixel2Cancer 优化版生成 — 固定步数、跳过坏死随机化、稳定生长。
直接调用 CUDA CA 底层 API，跳过 generate_tumor 的随机化逻辑。
"""
import sys, os, time, random
import numpy as np
import torch
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ── 中文 ──
_font = None
for fn in ['SimHei', 'Microsoft YaHei', 'Noto Sans SC']:
    try:
        font_manager.findfont(fn, fallback_to_default=False)
        _font = fn; break
    except: continue
if _font:
    matplotlib.rcParams['font.sans-serif'] = [_font, 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ── 项目 ──
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tumor_Synthesis"))
from cellular.cellular import update_cellular
from utils import Quantify, map_to_CT_value, get_predefined_texture, compute_anatomy_field
from sklearn.metrics import pairwise_distances

DATA_DIR = "G:/JHU_CA"
OUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "output_p2c_v2")

# ── 三个场景 ──
SCENARIOS = [
    {
        "name": "small_head",
        "title": "小肿瘤 · 胰头",
        "steps": 80,
        "seed_z": 110, "seed_y": 255, "seed_x": 240,  # 胰头区域手动种子
    },
    {
        "name": "medium_body",
        "title": "中等肿瘤 · 胰体",
        "steps": 150,
        "seed_z": 135, "seed_y": 255, "seed_x": 260,
    },
    {
        "name": "large_tail",
        "title": "大肿瘤 · 胰尾",
        "steps": 300,
        "seed_z": 158, "seed_y": 245, "seed_x": 220,
    },
]


def run_one(cropped_ct, cropped_mask, cropped_texture,
            steps, seed_point, organ_name="pancreas"):
    """Run full CA pipeline with fixed steps, NO necrosis randomizing."""
    D, H, W = cropped_ct.shape  # (z, y, x)
    organ_hu_lowerbound = 100
    outrange_standard_val = 160
    organ_standard_val = 0
    threshold = 10
    interval = (outrange_standard_val - organ_hu_lowerbound) // 3
    kernel_size = (3, 3, 3)

    # ── 1. 密度量化 ──
    select_organ = np.isin(cropped_mask, [1, 2])
    processed = cropped_ct.copy()
    processed[~select_organ] = outrange_standard_val
    processed[processed > outrange_standard_val] = outrange_standard_val
    processed_organ, density_map = Quantify(
        processed, organ_hu_lowerbound, organ_standard_val, outrange_standard_val)

    # ── 2. 解剖场 ──
    anatomy_field = compute_anatomy_field(
        cropped_ct, cropped_mask, select_organ, interval,
        organ_hu_lowerbound, outrange_standard_val)
    vessel_mask = anatomy_field == 2
    density_map[vessel_mask] = organ_hu_lowerbound + 2 * interval

    # ── 3. 初始化 state ──
    state_np = processed_organ.copy().astype(np.int32)
    sz, sy, sx = seed_point
    # 种子周围初始化几个细胞
    state_np[sz, sy, sx] = threshold // 2
    offsets = [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]
    for dz, dy, dx in offsets:
        nz, ny, nx = sz+dz, sy+dy, sx+dx
        if 0 <= nz < D and 0 <= ny < H and 0 <= nx < W and state_np[nz, ny, nx] == organ_standard_val:
            state_np[nz, ny, nx] = threshold // 2

    # ── 4. CUDA CA 生长 ──
    state = torch.tensor(state_np, dtype=torch.int32).cuda(0)
    density = torch.tensor(density_map, dtype=torch.int32).cuda(0)

    # 生长阶段 (flag=False)
    print(f"    生长: {steps} 步...", end=" ", flush=True)
    t0 = time.time()
    for i in range(steps + 1):
        state = update_cellular(
            state, density, kernel_size,
            (organ_hu_lowerbound, organ_standard_val, outrange_standard_val, threshold),
            flag=False,  # 只生长，不坏死
            grow_per_cell=1,
        ).clamp(max=(outrange_standard_val + 2))
    elapsed = time.time() - t0
    print(f"{elapsed:.1f}s")

    # ── 5. 后处理 ──
    tumor_np = state.cpu().numpy().copy()
    tumor_np[tumor_np >= outrange_standard_val] = 0
    tumor_np[tumor_np >= threshold] = threshold

    # 高斯模糊 (Z-wise)
    import cv2
    temp = tumor_np.astype(np.int16)
    for z in range(temp.shape[0]):
        temp[z] = cv2.GaussianBlur(temp[z], (3, 3), 0)
    tumor_np = temp

    tum_vox = (tumor_np > 0).sum()
    print(f"    肿瘤: {tum_vox} voxels")

    # ── 6. CT 值映射 ──
    img_out = map_to_CT_value(
        cropped_ct.copy().astype(np.float32),
        tumor_np.astype(np.float32),
        cropped_texture, density_map.astype(np.float32),
        threshold, outrange_standard_val, organ_hu_lowerbound, organ_standard_val,
        seed_point, death_flag=False, organ=organ_name,
    )

    # ── 7. Mask ──
    mask_out = cropped_mask.copy().astype(np.int32)
    mask_out[tumor_np > 0] = 2  # label 2 = tumour

    return img_out, mask_out, tumor_np, tum_vox, elapsed


def visualize(ct_orig, mask_orig, ct_synth, mask_synth, tumour_mask,
              scenario, out_path):
    """3-panel axial slice."""
    zs = np.argwhere(tumour_mask > 0)
    if len(zs) == 0:
        print("  无肿瘤，跳过可视化")
        return
    best_z = int(np.median(zs[:, 0]))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Panel 1: 原始 CT (裁剪后的)
    axes[0].imshow(ct_orig[best_z], cmap='gray', origin='lower', vmin=-100, vmax=300)
    axes[0].set_title(f'原始 CT (z切片={best_z})', fontsize=12)
    axes[0].axis('off')

    # Panel 2: 胰腺(绿) + 肿瘤(红)
    p_slc = (mask_orig[best_z] > 0)
    t_slc = tumour_mask[best_z].astype(bool)
    overlay = np.zeros((*ct_orig[best_z].shape, 3), dtype=np.float32)
    g = np.clip((ct_orig[best_z] + 150) / 450, 0, 1)
    overlay[..., 0] = overlay[..., 1] = overlay[..., 2] = g
    overlay[p_slc & ~t_slc, 1] = 0.45
    overlay[p_slc & ~t_slc, 0] = 0.15
    overlay[t_slc, 0] = 0.95
    overlay[t_slc, 1] = 0.05
    axes[1].imshow(overlay, origin='lower')
    axes[1].set_title('胰腺(绿) + 肿瘤(红)', fontsize=12)
    axes[1].axis('off')

    # Panel 3: 合成 CT
    axes[2].imshow(ct_synth[best_z], cmap='gray', origin='lower', vmin=-100, vmax=300)
    axes[2].set_title(f'合成 CT（含肿瘤）', fontsize=12)
    axes[2].axis('off')

    fig.suptitle(f"{scenario['title']} | steps={scenario['steps']} | 肿瘤={tumour_mask.sum()}vox",
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"  图片: {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 55)
    print("Pixel2Cancer 优化稳定版 — TCIA Pancreas")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("固定步数 | 跳过坏死随机化 | 固定种子点")
    print("=" * 55)

    # ── 加载数据 ──
    ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
    lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
    img  = sitk.GetArrayFromImage(ct).astype(np.float32)
    mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
    if mask.shape[0] > img.shape[0]:
        mask = mask[:img.shape[0]]
    print(f"\n数据: CT {img.shape}, 胰腺 {(mask>0).sum()} voxels")

    # ── 裁减胰腺包围盒减少计算量 ──
    zs, ys, xs = np.where(mask > 0)
    z0, z1 = max(zs.min()-5, 0), min(zs.max()+6, img.shape[0])
    y0, y1 = max(ys.min()-5, 0), min(ys.max()+6, img.shape[1])
    x0, x1 = max(xs.min()-5, 0), min(xs.max()+6, img.shape[2])

    cropped_img  = img[z0:z1, y0:y1, x0:x1].copy()
    cropped_mask = mask[z0:z1, y0:y1, x0:x1].copy()
    print(f"裁减: z=[{z0},{z1}] y=[{y0},{y1}] x=[{x0},{x1}] -> {cropped_img.shape}")

    # ── 纹理 ──
    print("\n生成纹理...")
    t0 = time.time()
    texture = get_predefined_texture((200, 200, 200), 6, 4)
    print(f"  纹理: {texture.shape}, {time.time()-t0:.1f}s")

    # ── 三次生成 ──
    for sc in SCENARIOS:
        # 种子点相对于裁减后的坐标
        rel_seed = (sc["seed_z"] - z0, sc["seed_y"] - y0, sc["seed_x"] - x0)

        print(f"\n{'='*50}")
        print(f"场景: {sc['title']}")
        print(f"  种子: (z={sc['seed_z']}, y={sc['seed_y']}, x={sc['seed_x']})")
        print(f"  步数: {sc['steps']}")

        # 裁减纹理
        D_c, H_c, W_c = cropped_img.shape
        tex_start = (random.randint(0, texture.shape[0]-D_c-1),
                     random.randint(0, texture.shape[1]-H_c-1),
                     random.randint(0, texture.shape[2]-W_c-1))
        cropped_tex = texture[
            tex_start[0]:tex_start[0]+D_c,
            tex_start[1]:tex_start[1]+H_c,
            tex_start[2]:tex_start[2]+W_c]

        synth_ct, synth_mask, tum_map, n_vox, t = run_one(
            cropped_img, cropped_mask, cropped_tex,
            sc["steps"], rel_seed)

        # 放回原图
        img_out = img.copy()
        mask_out = mask.copy()
        img_out[z0:z1, y0:y1, x0:x1] = synth_ct
        mask_out[z0:z1, y0:y1, x0:x1] = synth_mask

        # 可视化
        out_png = os.path.join(OUT_DIR, f"v2_{sc['name']}.png")
        visualize(cropped_img, cropped_mask, synth_ct, synth_mask,
                  tum_map, sc, out_png)

        # 保存 NIfTI
        sitk.WriteImage(sitk.GetImageFromArray(img_out.astype(np.int16)),
                        os.path.join(OUT_DIR, f"v2_{sc['name']}_ct.nii.gz"))
        sitk.WriteImage(sitk.GetImageFromArray(mask_out.astype(np.int16)),
                        os.path.join(OUT_DIR, f"v2_{sc['name']}_mask.nii.gz"))

        print(f"  -> 肿瘤={n_vox}vox  用时={t:.1f}s")

    print(f"\n{'='*55}")
    print(f"完成! 输出目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
