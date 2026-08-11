"""Bidirectional Tumor-Host Interaction CA runner.

Loop:
  CA growth → interaction accumulation H_tau → response A_tau → resistance R_tau → next step

Compares:
  (a) unidirectional (environment → tumor only, no response field)
  (b) bidirectional (environment ↔ tumor, with response field)
"""
import sys, os, time, random, copy
import numpy as np
import torch
import SimpleITK as sitk
from scipy.ndimage import label as ndlabel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

_font = None
for fn in ['SimHei', 'Microsoft YaHei', 'Noto Sans SC']:
    try:
        font_manager.findfont(fn, fallback_to_default=False); _font = fn; break
    except: continue
if _font: matplotlib.rcParams['font.sans-serif'] = [_font, 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# Fix DLL path
import torch as _t
os.environ['PATH'] = (
    r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(_t.__file__), 'lib') + ';'
    + os.environ.get('PATH', '')
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
from cellular.interaction_ca import (
    update_interaction, build_resistance_field, allocate_tensors, _HAS_CUDA
)
from utils import compute_anatomy_field
from host_response import HostResponseField
from pdac_anatomy import sample_pdac_seed, build_pdac_resistance, build_boundary_field

DATA_DIR = "G:/JHU_CA"
OUT_DIR  = "D:/code/JHU_CA/output_interaction_v2"
os.makedirs(OUT_DIR, exist_ok=True)

# ===== Base params (V2, per GPT review) =====
BASE_PARAMS = {
    'threshold': 10,
    'organ_standard_val': 0,
    'outrange_standard_val': 160,
    # 紧凑度：降低方向惯性权重（desmoplasia 实性硬结 → 减少分叶）
    'lambda_press': 0.5,
    'lambda_inv': 0.3,
    'lambda_boundary': 0.5,
    'c_inv': 1.0,
    'T': 1.0,                # fixed; avoid temp/weight scale confound
    'p_death': 0.0,          # R3 OFF during growth; necrosis from P2C-style phase
    'occupied_threshold': 24,
    'death_steps': 8,        # P2C-style necrosis spread iterations (~5% necrosis)
}


def run_bidirectional(ct_crop, mask_crop, select_organ, steps=200,
                      bidirectional=True, seed=42, update_every=5,
                      seed_override=None, head_at_low_axis=True,
                      patient_info=None, early_mode=False):
    """Run CA with optional host-response feedback.
    seed_override=(z,y,x): manually place tumor seed at this voxel.
    head_at_low_axis: which PCA-axis end is the pancreatic head.
    patient_info: RESERVED for patient-level screening priors only.
        V3.1: patient risk factors NO LONGER map to c_inv (RR describes
        P(cancer|risk), not P(invade neighbor|risk)). It is kept out of the
        CA growth pathway; use it only for case sampling / risk priors in
        downstream screening models. Do not pass it to affect tumor shape.
    early_mode: True for PRE-DIAGNOSTIC phenotype (T1): breakthrough is
        suppressed (extra-pancreatic tissue gets very high resistance, and
        any residual outside-gland tumor is zeroed). Early PDAC stays inside
        the gland (Gonda 2024: T1/T2 confined); late-stage T3 breakthrough
        is only produced when early_mode=False.
    """
    p = copy.deepcopy(BASE_PARAMS)
    seed_val = seed
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    # V3.1: c_inv is NOT modulated by patient risk factors (RR→c_inv removed).
    c_inv_eff = p['c_inv']
    
    # Fields
    anatomy = compute_anatomy_field(ct_crop, mask_crop, select_organ, 20, 100, 160)
    duct_mask = anatomy == 1
    vessel_mask = anatomy == 2
    # 上游方向：胰头在 x 大端时上游 = 朝 x 小（TCIA/MSD 一致）
    from sklearn.decomposition import PCA as _PCA
    _pan = np.argwhere(select_organ)
    _v = _PCA(n_components=3).fit(_pan).components_[0]
    upstream_dir = -_v if not head_at_low_axis else _v
    # V2: image-derived resistance proxy (no duct corridor / head-tail bias)
    resistance_np, excluded_np = build_pdac_resistance(
        ct_crop, select_organ, duct_mask, vessel_mask)
    # 场调优层（文献形态学先验）：浸润性边界 + 上游轴向引导 + 神经丛通道
    from field_tuning import tune_pdac_fields
    resistance_np, excluded_np, tuning = tune_pdac_fields(
        resistance_np, excluded_np, select_organ, duct_mask,
        upstream_dir, vessel_mask=vessel_mask,
        boundary_amp=0.20, axial_along=-0.30, seed=seed)
    # 神经丛吸引场（主血管周围，PNI 主动趋化 He 2025）
    # 作为额外 score 加权项传入 kernel 调用（见下方 peri_attract_map）
    peri_attract_map = tuning.get('peri_mask')
    if peri_attract_map is not None:
        peri_attract_map = peri_attract_map.astype(np.float32) * 0.10
    # Early mode (pre-diagnostic T1): suppress breakthrough — extra-pancreatic
    # tissue gets very high resistance; residual outside-gland tumor zeroed
    # after the run (early PDAC stays inside the gland per Gonda 2024).
    if early_mode:
        outside = ~select_organ
        resistance_np[outside] = 2.5  # near-blocking
        # keep pressure-interface flag (0x04) but no hard block (kernel is V3)
    # Pancreatic-boundary interaction field B_P (SDF exponential)
    boundary_np, sdf_np = build_boundary_field(select_organ, sigma_P=2.0)
    
    # Tensors
    tensors = allocate_tensors(ct_crop.shape)
    tensors['state'].zero_()
    tensors['resistance'].copy_(torch.from_numpy(resistance_np))
    tensors['excluded'].copy_(torch.from_numpy(excluded_np))
    tensors['pressure'].zero_()
    tensors['boundary_field'].copy_(torch.from_numpy(boundary_np))
    
    # Host response field (only for bidirectional mode)
    host = None
    if bidirectional:
        host = HostResponseField(
            ct_crop.shape, select_organ, duct_mask, excluded_np,
            update_every=update_every, decay_rate=0.02,
            contact_threshold=30, duct_influence_radius=5,
            head_at_low_axis=head_at_low_axis,
        )
    
    # Seed: PDAC epidemiology (head 60% / body 25% / tail 15%) + duct bias
    rng = np.random.default_rng(seed)
    sp = np.array(sample_pdac_seed(select_organ, duct_mask, rng=rng,
                                   head_prob=0.60, body_prob=0.25, duct_bias=0.6,
                                   head_at_low_axis=head_at_low_axis,
                                   seed_override=seed_override))
    tensors['state'][sp[0], sp[1], sp[2]] = 5
    
    # Run
    t0 = time.time()
    for step in range(steps + 1):
        update_interaction(
            tensors['state'], tensors['resistance'], tensors['excluded'],
            tensors['pressure'], tensors['boundary_field'],
            threshold=p['threshold'], organ_standard_val=p['organ_standard_val'],
            outrange_standard_val=p['outrange_standard_val'],
            lambda_press=p['lambda_press'], lambda_inv=p['lambda_inv'],
            lambda_boundary=p['lambda_boundary'],
            c_inv=c_inv_eff, T=p["T"],
            # R3 crowding death OFF during growth: necrosis comes from the
            # original-Pixel2Cancer-style necrosis phase below (matches P2C)
            p_death=0.0, occupied_threshold=p['occupied_threshold'],
            seed=seed_val, step=step,
        )
        
        # === Bidirectional feedback ===
        if host is not None and step > 10 and step % update_every == 0:
            state_np = tensors['state'].cpu().numpy()
            host.compute_H(state_np, tensors['pressure'].cpu().numpy(), step)
            host.update_A()
            new_R = host.apply_to_resistance(resistance_np)
            tensors['resistance'].copy_(torch.from_numpy(new_R))

    # === Necrosis phase (matches original Pixel2Cancer) ===
    # 50% chance, only if tumor large (steps > 30): seed a necrotic core at the
    # seed point, then spread -1 by infecting adjacent mature cells for
    # death_steps iterations. Necrosis volume is controlled by death_steps.
    np.random.seed(seed)
    death_steps = p.get('death_steps', 8)  # 8 => ~5% necrosis (P2C-equivalent)
    if np.random.randint(0, 2) == 0 and steps > 30:
        s_np = tensors['state'].cpu().numpy()
        s_np[sp[0], sp[1], sp[2]] = -1  # necrotic core at seed
        bias = max(int(steps / 10 - 2), 1)
        for _ in range(np.random.randint(5, 20)):  # initial random expansion
            off = np.random.randint(-bias, bias, 3)
            try:
                if s_np[sp[0]+off[0], sp[1]+off[1], sp[2]+off[2]] == p['threshold']:
                    s_np[sp[0]+off[0], sp[1]+off[1], sp[2]+off[2]] = -1
            except IndexError:
                pass
        tensors['state'].copy_(torch.from_numpy(s_np))
        for d in range(death_steps):  # infection spread
            update_interaction(
                tensors['state'], tensors['resistance'], tensors['excluded'],
                tensors['pressure'], tensors['boundary_field'],
                threshold=p['threshold'], organ_standard_val=p['organ_standard_val'],
                outrange_standard_val=p['outrange_standard_val'],
                lambda_press=p['lambda_press'], lambda_inv=p['lambda_inv'],
                lambda_boundary=p['lambda_boundary'],
                c_inv=c_inv_eff, T=p["T"],
                p_death=0.0, occupied_threshold=p['occupied_threshold'],
                seed=seed_val, step=1000 + d, death_mode=True,
            )
    
    elapsed = time.time() - t0
    state_np = tensors['state'].cpu().numpy()

    # Early mode: zero any residual extra-pancreatic tumor (T1 stays in gland)
    if early_mode:
        state_np[~select_organ] = 0
        tensors['state'].copy_(torch.from_numpy(state_np))
    
    # Metrics
    tumor = ((state_np >= p['threshold']) & 
             (state_np < p['outrange_standard_val']))
    n_tumor = tumor.sum()
    vol = n_tumor * 0.859**3
    eq_diam = 2 * (3 * vol / (4 * np.pi)) ** (1/3)
    
    # Connectivity
    lbl, nf = ndlabel(tumor.astype(np.uint8))
    sizes = [(lbl==i).sum() for i in range(1, nf+1)] if nf else [0]
    max_pct = max(sizes)/max(n_tumor,1)*100 if n_tumor else 0
    
    return {
        'state': state_np,
        'tumor': tumor,
        'n_tumor': n_tumor,
        'eq_diam': eq_diam,
        'n_components': nf,
        'max_component_pct': max_pct,
        'host': host,
        'elapsed': elapsed,
    }


def visualize_compare(ct_crop, mask_crop, res_uni, res_bi, out_path):
    """4-panel: unidirectional vs bidirectional, with A field."""
    # Best z slice
    all_zs = []
    for r in [res_uni, res_bi]:
        zs = np.argwhere(r['tumor'])
        if len(zs): all_zs.append(np.median(zs[:,0]))
    best_z = int(np.median(all_zs)) if all_zs else ct_crop.shape[0]//2
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    for row, (res, title) in enumerate([
        (res_uni, "单向 (无响应场)"),
        (res_bi, "双向 (含胰腺响应场)"),
    ]):
        ct_sl = ct_crop[best_z]
        p_sl = (mask_crop[best_z] > 0)
        t_sl = res['tumor'][best_z]
        
        # Panel 1: CT + tumor overlay
        ov = np.zeros((*ct_sl.shape, 3), dtype=np.float32)
        g = np.clip((ct_sl + 150)/450, 0, 1)
        ov[..., 0] = ov[..., 1] = ov[..., 2] = g
        ov[p_sl & ~t_sl, 1] = 0.45
        ov[p_sl & ~t_sl, 0] = 0.15
        ov[t_sl, 0] = 0.95
        ov[t_sl, 1] = 0.05
        axes[row, 0].imshow(ov, origin='lower')
        axes[row, 0].set_title(f"{title}\n肿瘤={res['n_tumor']}vox", fontsize=11)
        axes[row, 0].axis('off')
        
        # Panel 2: A field (only bidirectional has it)
        if res['host'] is not None:
            A_vis = res['host'].get_visualization()[best_z]
            im = axes[row, 1].imshow(A_vis, cmap='YlOrRd', origin='lower', vmin=0, vmax=1)
            axes[row, 1].set_title(f"胰腺响应场 A\nmin={res['host'].A.min():.2f} "
                                   f"萎缩={(res['host'].A<0.8).sum()}vox", fontsize=11)
            axes[row, 1].axis('off')
            if row == 1:
                plt.colorbar(im, ax=axes[row,1], fraction=0.046)
        else:
            axes[row, 1].text(0.5, 0.5, "无响应场", ha='center', va='center', fontsize=14)
            axes[row, 1].axis('off')
    
    fig.suptitle("Tumor-Host Interaction: 单向 vs 双向", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    print("=" * 55)
    print("Tumor-Host Interaction-Field CA")
    print("=" * 55)
    
    # Load data
    ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
    lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
    img = sitk.GetArrayFromImage(ct).astype(np.float32)
    mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
    if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]
    
    zs, ys, xs = np.where(mask > 0)
    z0, z1 = max(zs.min()-5,0), min(zs.max()+6, img.shape[0])
    y0, y1 = max(ys.min()-5,0), min(ys.max()+6, img.shape[1])
    x0, x1 = max(xs.min()-5,0), min(xs.max()+6, img.shape[2])
    ct_crop = img[z0:z1, y0:y1, x0:x1].copy()
    mask_crop = mask[z0:z1, y0:y1, x0:x1]
    select_organ = (mask_crop > 0)
    print(f"Pancreas crop: {ct_crop.shape}, organ={select_organ.sum()}vox")
    
    # Run unidirectional (baseline)
    print("\n[1/2] Running unidirectional (no host response)...")
    res_uni = run_bidirectional(ct_crop, mask_crop, select_organ,
                                 steps=200, bidirectional=False, seed=42)
    print(f"  Tumor: {res_uni['n_tumor']}vox, d={res_uni['eq_diam']:.1f}mm, "
          f"comp={res_uni['n_components']}")
    
    # Run bidirectional (with host response)
    print("\n[2/2] Running bidirectional (with host response)...")
    res_bi = run_bidirectional(ct_crop, mask_crop, select_organ,
                                steps=200, bidirectional=True, seed=42)
    print(f"  Tumor: {res_bi['n_tumor']}vox, d={res_bi['eq_diam']:.1f}mm, "
          f"comp={res_bi['n_components']}")
    if res_bi['host']:
        print(f"  A field: min={res_bi['host'].A.min():.3f}, "
              f"mean={res_bi['host'].A.mean():.3f}, "
              f"atrophied(<0.8)={(res_bi['host'].A<0.8).sum()}vox")
    
    # Visualize
    vis_path = os.path.join(OUT_DIR, "bidirectional_v1.png")
    visualize_compare(ct_crop, mask_crop, res_uni, res_bi, vis_path)
    
    # Summary
    print(f"\n{'='*55}")
    print(f"对比: 单向 vs 双向")
    print(f"  单向: 肿瘤 {res_uni['n_tumor']}vox")
    print(f"  双向: 肿瘤 {res_bi['n_tumor']}vox "
          f"({(res_bi['n_tumor']/max(res_uni['n_tumor'],1)-1)*100:+.1f}% vs 单向)")
    print(f"  胰腺响应场: {res_bi['host'].A.min():.2f} min, "
          f"{(res_bi['host'].A<0.8).sum()} voxels atrophied")
    print(f"\n输出: {vis_path}")


if __name__ == "__main__":
    if not _HAS_CUDA:
        print("ERROR: Interaction CUDA kernel not compiled.")
    else:
        main()
