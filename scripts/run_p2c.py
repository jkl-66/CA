"""Pixel2Cancer CUDA CA generation on TCIA pancreas data.
3 tumours with different parameters + visualization.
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
from utils import generate_tumor, get_predefined_texture, Quantify, map_to_CT_value

DATA_DIR = "G:/JHU_CA"
OUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "output_p2c")

# ── 三个生成场景 ──
SCENARIOS = [
    {
        "name": "small_head",
        "title": "小肿瘤 · 胰头",
        "steps": 60,
        "organ": "pancreas",
        "seed_region": (99, 130, 219, 288, 192, 353),  # z_min,z_max, y_min,y_max, x_min,x_max
    },
    {
        "name": "medium_body",
        "title": "中等肿瘤 · 胰体",
        "steps": 90,
        "organ": "pancreas",
        "seed_region": (120, 150, 219, 288, 192, 353),
    },
    {
        "name": "large_tail_necrosis",
        "title": "大肿瘤伴坏死 · 胰尾",
        "steps": 130,
        "organ": "pancreas",
        "seed_region": (140, 169, 219, 288, 192, 353),
    },
]


class Args:
    """Minimal args object with .gpu attribute."""
    def __init__(self, gpu=0):
        self.gpu = gpu


def make_texture(shape, sigma_as=(3, 6, 9), sigma_bs=(4, 7)):
    """Generate one predefined texture for pancreas."""
    best = None
    for sa in sigma_as:
        for sb in sigma_bs:
            tex = get_predefined_texture(shape, sa, sb)
            if best is None or tex.sum() > best.sum():
                best = tex
    print(f"  Texture shape: {best.shape}, range=[{best.min():.3f},{best.max():.3f}]")
    return best


def run_one_scenario(img_full, mask_full, scenario, texture, args):
    """Run generate_tumor on a cropped region, return synthetic CT + tumour mask + metadata."""
    z0, z1, y0, y1, x0, x1 = scenario["seed_region"]

    # 裁剪到器官包围盒（generate_tumor 内部也会做，我们只是传全图）
    cropped_img = img_full[z0:z1, y0:y1, x0:x1].copy()
    cropped_mask = mask_full[z0:z1, y0:y1, x0:x1].copy()

    print(f"\n{'='*55}")
    print(f"场景: {scenario['title']}")
    print(f"  裁剪区域: z=[{z0},{z1}] y=[{y0},{y1}] x=[{x0},{x1}]")
    print(f"  steps={scenario['steps']}, organ={scenario['organ']}")

    steps = scenario["steps"]
    kernel_size = (3, 3, 3)
    organ_hu_lowerbound = 100
    outrange_standard_val = 160
    organ_standard_val = 0
    threshold = 10

    t0 = time.time()
    # generate_tumor 返回 (img_synth, mask_synth) — 注意是全图尺寸！
    img_out, mask_out = generate_tumor(
        img_full.copy(), mask_full.copy(), texture,
        steps, kernel_size, organ_standard_val,
        organ_hu_lowerbound, outrange_standard_val,
        threshold, scenario["organ"], args,
    )
    elapsed = time.time() - t0

    # 提取肿瘤区域
    tumour_voxels = (mask_out > mask_full).sum()
    print(f"  完成: {elapsed:.1f}s, 新增肿瘤={tumour_voxels}voxels")
    return img_out, mask_out, tumour_voxels, elapsed


def visualize(img_orig, mask_orig, img_synth, mask_synth, scenario, out_path):
    """Save 3-panel axial slice comparison."""
    # 找到肿瘤最集中的 z 切片
    tumour_mask = (mask_synth > mask_orig)
    zs = np.argwhere(tumour_mask > 0)
    if len(zs) == 0:
        print("  无肿瘤，跳过可视化")
        return
    best_z = int(np.median(zs[:, 0]))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Panel 1: 原始 CT
    ct_slice = img_orig[best_z]
    axes[0].imshow(ct_slice, cmap='gray', origin='lower', vmin=-100, vmax=300)
    axes[0].set_title(f'原始 CT (z={best_z})', fontsize=13)
    axes[0].axis('off')

    # Panel 2: 胰腺(绿) + 肿瘤(红) 叠加
    p_slice = (mask_orig[best_z] > 0)
    t_slice = tumour_mask[best_z]
    overlay = np.zeros((*ct_slice.shape, 3), dtype=np.float32)
    grey = np.clip((ct_slice + 150) / 450, 0, 1)
    overlay[..., 0] = overlay[..., 1] = overlay[..., 2] = grey
    overlay[p_slice & ~t_slice, 1] = 0.45
    overlay[p_slice & ~t_slice, 0] = 0.15
    overlay[t_slice, 0] = 0.95
    overlay[t_slice, 1] = 0.05
    axes[1].imshow(overlay, origin='lower')
    axes[1].set_title('胰腺(绿) + 肿瘤(红)', fontsize=13)
    axes[1].axis('off')

    # Panel 3: 合成 CT
    syn_slice = img_synth[best_z]
    axes[2].imshow(syn_slice, cmap='gray', origin='lower', vmin=-100, vmax=300)
    axes[2].set_title(f'合成 CT（含肿瘤）', fontsize=13)
    axes[2].axis('off')

    fig.suptitle(f"{scenario['title']} | 肿瘤={tumour_mask.sum()}vox | steps={scenario['steps']}",
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"  保存: {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    args = Args(gpu=0)

    print("=" * 55)
    print("Pixel2Cancer 生成 — TCIA Pancreas")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 55)

    # ── 1. 加载数据 ──
    print(f"\n加载: {DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
    ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
    lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
    img  = sitk.GetArrayFromImage(ct).astype(np.float32)   # (z, y, x)
    mask = sitk.GetArrayFromImage(lbl).astype(np.int32)

    # 对齐 z 维度
    if mask.shape[0] > img.shape[0]:
        mask = mask[:img.shape[0], :, :]
    print(f"  CT: {img.shape}, mask: {mask.shape}, 胰腺: {(mask>0).sum()}vox")

    # ── 2. 纹理 ──
    print("\n生成预定义纹理...")
    t0 = time.time()
    texture = make_texture((500, 500, 500))
    print(f"  纹理生成: {time.time()-t0:.1f}s")

    # ── 3. 三次生成 ──
    results = []
    for i, scenario in enumerate(SCENARIOS):
        img_out, mask_out, n_tum, t = run_one_scenario(img, mask, scenario, texture, args)

        # 可视化 (Axial 切片)
        out_path = os.path.join(OUT_DIR, f"p2c_{scenario['name']}.png")
        visualize(img, mask, img_out, mask_out, scenario, out_path)

        # 也保存 NIfTI
        sitk.WriteImage(sitk.GetImageFromArray(img_out.astype(np.int16)),
                        os.path.join(OUT_DIR, f"p2c_{scenario['name']}_ct.nii.gz"))
        sitk.WriteImage(sitk.GetImageFromArray((mask_out).astype(np.int16)),
                        os.path.join(OUT_DIR, f"p2c_{scenario['name']}_mask.nii.gz"))

        results.append((scenario['name'], n_tum, t))

    # ── 4. 总结 ──
    print(f"\n{'='*55}")
    print("完成! 结果:")
    for name, n_tum, t in results:
        print(f"  {name:25s}  肿瘤={n_tum:>5d}vox  用时={t:.1f}s")
    print(f"\n输出目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
