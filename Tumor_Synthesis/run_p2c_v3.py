"""Pixel2Cancer 完整版生成 — 使用原生 generate_tumor，保留所有 condition
包括: 解剖场(导管偏置+血管屏障) | 缺氧凋亡 | 坏死阶段 | 器官约束
"""
import sys, os, time, random
import numpy as np
import torch
import SimpleITK as sitk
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
from utils import generate_tumor, get_predefined_texture

DATA_DIR = "G:/JHU_CA"
OUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "output_p2c_v3")


class Args:
    def __init__(self, gpu=0):
        self.gpu = gpu


def make_texture(shape=(300, 300, 300)):
    best = None
    for sa in [3, 6, 9]:
        for sb in [4, 7]:
            tex = get_predefined_texture(shape, sa, sb)
            if best is None or tex.sum() > best.sum():
                best = tex
    return best


def visualize_from_full(ct_orig, mask_orig, ct_synth, mask_synth, title, out_path):
    """找到肿瘤最集中的轴向切片，显示3面板对比。
    ct_orig/mask_orig 是全图 (z,y,x), ct_synth/mask_synth 也是全图。
    """
    tumour = (mask_synth > 1)  # label=2 = 肿瘤
    zs = np.argwhere(tumour)
    if len(zs) == 0:
        print("  无肿瘤")
        return
    best_z = int(np.median(zs[:, 0]))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 原始CT
    axes[0].imshow(ct_orig[best_z], cmap='gray', origin='lower', vmin=-100, vmax=300)
    axes[0].set_title(f'原始 CT (z切片={best_z})', fontsize=13)
    axes[0].axis('off')

    # 胰腺(绿) + 肿瘤(红) overlay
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

    # 合成CT
    axes[2].imshow(ct_synth[best_z], cmap='gray', origin='lower', vmin=-100, vmax=300)
    axes[2].set_title(f'合成 CT（含肿瘤）', fontsize=13)
    axes[2].axis('off')

    fig.suptitle(f"{title} | 肿瘤={int(tumour.sum())}vox", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"  图片: {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    args = Args(gpu=0)

    print("=" * 55)
    print("Pixel2Cancer 完整版 — 保留全部原生 condition")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 55)

    # ── 数据 ──
    ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
    lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
    img  = sitk.GetArrayFromImage(ct).astype(np.float32)
    mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
    if mask.shape[0] > img.shape[0]:
        mask = mask[:img.shape[0]]
    print(f"\n数据: CT {img.shape}, 胰腺 {(mask>0).sum()} vox")

    # ── 纹理 ──
    print("生成纹理...")
    t0 = time.time()
    texture = make_texture((200, 200, 200))
    print(f"  纹理: {texture.shape}, {time.time()-t0:.1f}s")

    # ── 三次生成（使用不同的随机种子，每次 results 不同） ──
    # generate_tumor 内部已包含: 
    #   - 解剖场(导管偏置60%+血管屏障)
    #   - 缺氧凋亡（每3步检查局部密度>60%）
    #   - 坏死阶段（steps>30时50%概率触发）
    #   - 器官约束（tumor_out[非器官]=0）
    #   - 纹理CT映射（含脂肪处理）

    experiments = [
        ("exp1_head",     "场景1 · 胰头",     42),
        ("exp2_body",     "场景2 · 胰体",     123),
        ("exp3_tail",     "场景3 · 胰尾",     789),
    ]

    for name, title, seed in experiments:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        print(f"\n{'='*50}")
        print(f"{title}  (seed={seed})")

        # 传入较大的 steps（内部 randint(5, steps) 随机取，确保最大步数够用）
        # 坏死触发条件: steps > Tumor_size['pancreas']=30，且 death==0 (50%)
        # 坏死扩散: int(steps/7+1) 步死亡传播
        steps = 300
        print(f"  steps_max={steps} (内部取随机值: 5 到 {steps})")

        t0 = time.time()
        img_out, mask_out = generate_tumor(
            img.copy(), mask.copy(), texture,
            steps,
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
        print(f"  完成: {elapsed:.1f}s, 肿瘤={tumour}vox")

        # 保存NIfTI
        sitk.WriteImage(sitk.GetImageFromArray(img_out.astype(np.int16)),
                        os.path.join(OUT_DIR, f"{name}_ct.nii.gz"))
        sitk.WriteImage(sitk.GetImageFromArray(mask_out.astype(np.int16)),
                        os.path.join(OUT_DIR, f"{name}_mask.nii.gz"))

        # 可视化
        vis_path = os.path.join(OUT_DIR, f"{name}.png")
        visualize_from_full(img, mask, img_out, mask_out,
                            f"{title} | steps~5-{steps}", vis_path)

    print(f"\n{'='*55}")
    print(f"完成! 输出: {OUT_DIR}")


if __name__ == "__main__":
    main()
