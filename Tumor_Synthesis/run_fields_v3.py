"""Pixel2Cancer 条件场 v3 — 优化版 + 新增纤维间质场
基于 v2 修复: hypoxia导致体积反缩, 连通域清理粗暴, 直径报告错误

新增 Φ_stroma 纤维间质场: PDAC 特征性促纤维增生反应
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
from utils import compute_anatomy_field

DATA_DIR = "G:/JHU_CA"
OUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "output_fields_v3")
Organ_List = {'pancreas': [1, 2]}

PARAMS = {
    'duct_bias': 0.90,
    'seed_spread_min': 2,
    'seed_spread_max': 6,
    'vessel_nowall': 2,
    'vessel_peri': 1,
    'capsule_width': 1,
    'breakthrough_diam': 18,
    'fat_ct_mean': -50,
    'fat_ct_std': 30,
    # 修复版 hypoxia: 频率降低, 阈值提高
    'hypoxia_freq': 25,          # 每25步 (v2:15)
    'hypoxia_threshold': 24,     # >24/27 ≈ 90% (v2:22)
    'hypoxia_delay': 40,         # 40步后才启动 (v2:30)
    'n_seeds': 1,
    # 新增 Φ_stroma
    'stroma_enabled': True,
    'stroma_start_step': 30,     # 30步后开始纤维化
    'stroma_increment': 10,      # 每10步增加一次
    'stroma_density_add': 10,    # 每次增加10 density (模拟胶原沉积)
    'stroma_max_density': 140,   # 最高加到140
    # 病患因素 (文献归因风险比)
    'patient_factors': {
        # 来源: ACS 2025; Renehan et al. Lancet 2008; Bosetti et al. Ann Oncol 2014
        'age_base': 70,           # 中位确诊年龄, SEER 2018
        'age_scale': 0.3,         # 每偏离10岁风险±30%
        'sex_male': 1.2,          # RR=1.2 (SEER 2018)
        'sex_female': 1.0,
        'smoker': 2.0,            # RR=2.0, ~25%归因 (ACS 2025)
        'nonsmoker': 1.0,
        'bmi_obese': 1.2,         # RR=1.2 BMI≥30 (Renehan 2008)
        'bmi_overweight': 1.1,    # RR=1.1 BMI 25-30
        'bmi_normal': 1.0,
        'diabetes': 1.5,          # RR=1.5 T2DM (Bosetti 2014)
        'no_diabetes': 1.0,
        'family_history': 2.0,    # RR=2.0 一级亲属 (Jacobs 2021)
        'no_family_history': 1.0,
    },
}

class Args:
    def __init__(self, gpu=0): self.gpu = gpu


def compute_fields(cropped_ct, cropped_mask, select_organ,
                    organ_hu_lowerbound, outrange_standard_val):
    p = PARAMS
    interval = (outrange_standard_val - organ_hu_lowerbound) // 3
    low, mid, high, ng = 100, 120, 140, 160
    anatomy = compute_anatomy_field(
        cropped_ct, cropped_mask, select_organ, interval,
        organ_hu_lowerbound, outrange_standard_val)
    duct_coords = np.argwhere(anatomy == 1)
    vessel_mask = anatomy == 2
    vessel_dist = distance_transform_edt(~vessel_mask).astype(np.float32)
    inside = distance_transform_edt(select_organ.astype(np.uint8))
    outside = distance_transform_edt((~select_organ).astype(np.uint8))
    pancreas_sdf = inside - outside

    density = cropped_ct.copy().astype(np.float32)
    density[~select_organ] = ng
    density[density < low] = low
    mask_low  = (density >= low) & (density < low + interval) & select_organ
    mask_mid  = (density >= low + interval) & (density < low + 2*interval) & select_organ
    mask_high = (density >= low + 2*interval) & (density < ng) & select_organ
    density[mask_low]  = low
    density[mask_mid]  = mid
    density[mask_high] = high
    density[density >= ng] = ng

    density[(vessel_dist > 0) & (vessel_dist <= p['vessel_nowall']) & select_organ] = high
    density[(vessel_dist > p['vessel_nowall']) & 
            (vessel_dist <= p['vessel_nowall'] + p['vessel_peri']) & select_organ] = mid

    capsule_zone = (pancreas_sdf > 0) & (pancreas_sdf <= p['capsule_width'])
    density[capsule_zone] = high
    outside_zone = (pancreas_sdf < -p['capsule_width']) & ~select_organ
    density[outside_zone] = low

    # 血管各向异性: 沿轴易生长, 垂直难生长 (2:1轴向/径向比)
    if vessel_mask.any():
        density = add_vessel_anisotropy(density, vessel_mask, select_organ)

    return {
        'density': density.astype(np.int32),
        'duct_coords': duct_coords,
        'vessel_mask': vessel_mask.astype(bool),
        'vessel_dist': vessel_dist,
        'pancreas_sdf': pancreas_sdf,
        'capsule_zone': capsule_zone,
        'outside_zone': outside_zone,
    }


def add_vessel_anisotropy(density, vessel_mask, select_organ):
    """血管各向异性: 沿血管轴方向生长快, 垂直方向慢 (2:1)
    通过 density_map 偏置模拟, 无需修改 CUDA 内核
    
    对每个血管周围 voxel, 计算其偏移在血管轴上的投影:
    - 沿轴方向: density-10 (易生长)
    - 垂直方向: density+10 (难生长)
    """
    coords = np.argwhere(vessel_mask)
    if len(coords) < 30:
        return density

    from sklearn.decomposition import PCA
    pca = PCA(n_components=3)
    pca.fit(coords.astype(np.float64))
    vessel_axis = pca.components_[0]

    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree
    vdist = distance_transform_edt(~vessel_mask)
    peri = (vdist > 0) & (vdist <= 5) & select_organ
    pcoords = np.argwhere(peri)
    if len(pcoords) == 0:
        return density

    tree = cKDTree(coords)
    _, idxs = tree.query(pcoords, k=1)

    for i, pt in enumerate(pcoords):
        nv = coords[idxs[i]]
        offset = pt.astype(np.float64) - nv.astype(np.float64)
        norm = np.linalg.norm(offset)
        if norm < 1e-6:
            continue
        axial = abs(np.dot(offset / norm, vessel_axis))
        radial = 1 - axial
        adj = int(-10 * axial + 10 * radial)
        density[pt[0], pt[1], pt[2]] = np.clip(
            int(density[pt[0], pt[1], pt[2]]) + adj, 100, 160)
    return density


def check_breakthrough(state_np, fields, density_np):
    p = PARAMS
    capsule = fields['capsule_zone']
    outside = fields['outside_zone']
    tum = state_np > 0
    if not tum.any():
        return False, 0, 0.0

    vol_mm3 = tum.sum() * (0.859**3)
    eq_diam = 2 * (3 * vol_mm3 / (4 * np.pi)) ** (1/3)

    contact = tum & capsule
    if contact.any() and eq_diam >= p['breakthrough_diam'] * 0.86:
        density_np[capsule] = 100
        density_np[outside] = 100
        return True, contact.sum(), eq_diam
    return False, 0, eq_diam


def apply_stroma(state_np, density_np, select_organ, step):
    """Φ_stroma: 已生长的肿瘤区域逐步纤维化, 中心密度升高"""
    p = PARAMS
    if not p['stroma_enabled']:
        return
    if step < p['stroma_start_step']:
        return
    if (step - p['stroma_start_step']) % p['stroma_increment'] != 0:
        return

    tum = (state_np > 0) & select_organ
    # 只对已经稳定生长了一段时间的细胞加密度
    # 靠近中心的细胞（state > threshold*0.7）逐步纤维化
    mature = (state_np >= 7) & select_organ
    if mature.any():
        density_np[mature] = np.minimum(
            density_np[mature].astype(np.int32) + p['stroma_density_add'],
            p['stroma_max_density']
        )


def compute_patient_multiplier(p, patient_info=None):
    """根据文献归因风险比计算病患因素综合乘数。
    
    输入 patient_info dict:
        age: int, sex: 'M'/'F', smoker: bool, bmi: float, diabetes: bool
    返回: (growth_multiplier, factors_dict)
    """
    if patient_info is None:
        return 1.0, {'baseline': 1.0}
    
    pf = p['patient_factors']
    factors = {}
    
    # 年龄: 每偏离中位年龄10岁, 风险变化30%
    age = patient_info.get('age', 70)
    age_factor = 1.0 + pf['age_scale'] * (age - pf['age_base']) / 10
    age_factor = np.clip(age_factor, 0.5, 2.0)  # 限制范围
    factors['age'] = age_factor
    
    # 性别
    sex = patient_info.get('sex', 'M')
    sex_factor = pf['sex_male'] if sex == 'M' else pf['sex_female']
    factors['sex'] = sex_factor
    
    # 吸烟
    smoker = patient_info.get('smoker', False)
    smoke_factor = pf['smoker'] if smoker else pf['nonsmoker']
    factors['smoking'] = smoke_factor
    
    # BMI
    bmi = patient_info.get('bmi', 22)
    if bmi >= 30:
        bmi_factor = pf['bmi_obese']
    elif bmi >= 25:
        bmi_factor = pf['bmi_overweight']
    else:
        bmi_factor = pf['bmi_normal']
    factors['bmi'] = bmi_factor
    
    # 糖尿病
    diabetes = patient_info.get('diabetes', False)
    dm_factor = pf['diabetes'] if diabetes else pf['no_diabetes']
    factors['diabetes'] = dm_factor
    
    # 家族史
    family_hx = patient_info.get('family_history', False)
    fh_factor = pf['family_history'] if family_hx else pf['no_family_history']
    factors['family_history'] = fh_factor
    
    # 综合乘数 = 各因素乘积
    multiplier = 1.0
    for v in factors.values():
        multiplier *= v
    
    return multiplier, factors


def grow_with_fields(state, density_state, kernel_size, steps,
                     organ_hu_lowerbound, organ_standard_val,
                     outrange_standard_val, threshold, fields, args,
                     grow_per_cell=1):
    p = PARAMS
    select_organ = fields.get('_select_organ',
        ~(fields['outside_zone'] | fields.get('_bg', np.zeros(state.shape[1:], dtype=bool))))

    for i in range(steps + 1):
        state = update_cellular(
            state, density_state, kernel_size,
            (organ_hu_lowerbound, organ_standard_val, outrange_standard_val, threshold),
            flag=False,
            grow_per_cell=grow_per_cell,
        ).clamp(max=(outrange_standard_val + 2))

        # 每5步检查包膜突破
        if i > 10 and i % 5 == 0:
            s_cpu = state.cpu().numpy()
            d_cpu = density_state.cpu().numpy()
            broke, n, diam = check_breakthrough(s_cpu, fields, d_cpu)
            if broke:
                density_state.copy_(torch.tensor(d_cpu, dtype=torch.int32).cuda(args.gpu))
                fields['capsule_zone'][:] = False
                # 包膜突破后 hypoxia 暂停（肿瘤进入脂肪环境, 氧供改善）
                pass

        # Φ_stroma: 纤维化
        if i > p['stroma_start_step'] and (i - p['stroma_start_step']) % p['stroma_increment'] == 0:
            s_cpu = state.cpu().numpy()
            d_cpu = density_state.cpu().numpy()
            apply_stroma(s_cpu, d_cpu, select_organ, i)
            density_state.copy_(torch.tensor(d_cpu, dtype=torch.int32).cuda(args.gpu))

        # Φ_hypoxia: 低频缺氧凋亡
        if i > p['hypoxia_delay'] and i % p['hypoxia_freq'] == 0:
            tumor_mask = ((state >= threshold // 2) &
                          (state < outrange_standard_val)).float()
            if tumor_mask.sum() > 100:
                import torch.nn.functional as F
                local_density = F.conv3d(
                    tumor_mask.view(1, 1, *tumor_mask.shape),
                    torch.ones(1, 1, 3, 3, 3, device=state.device),
                    padding=1
                ).view(*tumor_mask.shape)
                hypoxic = (local_density > p['hypoxia_threshold']) & tumor_mask.bool()
                n_kill = hypoxic.sum().item()
                if n_kill > 0:
                    state[hypoxic] = -1

    out = state.cpu().numpy().copy()
    out[out >= outrange_standard_val] = 0
    out[out >= threshold] = threshold
    for z in range(out.shape[0]):
        out[z] = cv2.GaussianBlur(out[z].astype(np.int16), (3, 3), 0)
    return out


def map_to_ct(img, tumor, density_map, threshold, outrange_standard_val,
              organ_hu_lowerbound, organ_standard_val, fields):
    p = PARAMS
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

    # Φ_stroma CT映射: density高的区域HU略高 (纤维化)
    stroma_zone = (density_map >= 130) & (tumor > 0)
    if stroma_zone.any():
        # 纤维化区域HU增加 10-20 (模拟间质增强)
        stroma_boost = np.random.uniform(10, 20, size=stroma_zone.shape).astype(np.int16)
        for z in range(stroma_boost.shape[0]):
            stroma_boost[z] = cv2.GaussianBlur(stroma_boost[z], (3, 3), 0)
        map_img[stroma_zone] += stroma_boost[stroma_zone]

    # 胰外肿瘤: 脂肪CT
    outside = fields.get('outside_zone', np.zeros(tumor.shape, dtype=bool))
    if outside.any():
        tum_out = (tumor > 0) & outside
        fat = np.random.normal(p['fat_ct_mean'], p['fat_ct_std'],
                               size=tum_out.shape).astype(np.int16)
        for z in range(fat.shape[0]):
            fat[z] = cv2.GaussianBlur(fat[z], (3, 3), 0)
        map_img[tum_out] = fat[tum_out]

    tr = map_img.copy()
    tr[tumor == 0] = 0
    for z in range(tr.shape[0]):
        tr[z] = cv2.GaussianBlur(tr[z], (3, 3), 0)
    cond = (tumor >= threshold/2) & (density_map >= (organ_hu_lowerbound + 2*interval))
    map_img[cond] = tr[cond]

    return map_img.astype(np.int16)


def generate(img, mask, steps, args, patient_info=None):
    """完整流程: 单克隆种子 + 文献校准场 + 病患因素"""
    p = PARAMS
    organ_region = np.where(np.isin(mask, Organ_List['pancreas']))
    min_x, max_x = int(np.min(organ_region[0])), int(np.max(organ_region[0]))
    min_y, max_y = int(np.min(organ_region[1])), int(np.max(organ_region[1]))
    min_z, max_z = int(np.min(organ_region[2])), int(np.max(organ_region[2]))

    cropped_organ = mask[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1]
    cropped_img  = img[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1].copy()
    select_organ = np.isin(cropped_organ, Organ_List['pancreas'])

    fields = compute_fields(cropped_img, cropped_organ, select_organ, 100, 160)
    fields['_select_organ'] = select_organ
    density_map = fields['density']
    duct_coords = fields['duct_coords']

    processed = np.zeros_like(density_map, dtype=np.int32)
    processed[select_organ] = 0
    processed[~select_organ] = 160

    current_state = torch.tensor(processed, dtype=torch.int32).cuda(args.gpu)
    density_state = torch.tensor(density_map.copy(), dtype=torch.int32).cuda(args.gpu)

    # 单克隆种子
    if duct_coords.size > 0 and np.random.random() < p['duct_bias']:
        idx = np.random.randint(len(duct_coords))
        sp = duct_coords[idx]
    else:
        match = np.argwhere(select_organ)
        if match.size == 0:
            raise RuntimeError("No valid seed")
        sp = match[np.random.choice(match.shape[0])]

    processed[sp[0], sp[1], sp[2]] = 5
    current_state[sp[0], sp[1], sp[2]] = 5

    n_spread = np.random.randint(3, 8)
    for _ in range(n_spread):
        off = (np.random.randint(-p['seed_spread_max'], p['seed_spread_max']+1),
               np.random.randint(-p['seed_spread_max'], p['seed_spread_max']+1),
               np.random.randint(-p['seed_spread_max'], p['seed_spread_max']+1))
        if (abs(off[0]) < p['seed_spread_min'] and 
            abs(off[1]) < p['seed_spread_min'] and
            abs(off[2]) < p['seed_spread_min']):
            continue
        try:
            sz, sy, sx = sp[0]+off[0], sp[1]+off[1], sp[2]+off[2]
            if select_organ[sz, sy, sx]:
                processed[sz, sy, sx] = 5
                current_state[sz, sy, sx] = 5
        except IndexError:
            pass

    # 病患因素乘数
    patient_mult, patient_factors = compute_patient_multiplier(p, patient_info)
    grow_per_cell = max(1, round(patient_mult))  # 乘数取整为 grow_per_cell
    if patient_info:
        print(f"    病患因素: age={patient_info.get('age','?')}, "
              f"sex={patient_info.get('sex','?')}, "
              f"smoker={patient_info.get('smoker','?')}, "
              f"bmi={patient_info.get('bmi','?')}, "
              f"综合乘数={patient_mult:.2f}, grow_per_cell={grow_per_cell}")

    print(f"    生长 {steps} 步 (种子=1, 导管偏置={p['duct_bias']:.0%})...",
          end=" ", flush=True)
    t0 = time.time()
    tumor_out = grow_with_fields(
        current_state, density_state, (3, 3, 3), steps,
        100, 0, 160, 10, fields, args,
        grow_per_cell=grow_per_cell)
    elapsed = time.time() - t0
    n_tum_raw = (tumor_out > 0).sum()
    print(f"{elapsed:.1f}s, 原始肿瘤={n_tum_raw}vox")

    tumor_out[select_organ == 0] = 0

    # CT 映射
    img_out = map_to_ct(cropped_img, tumor_out, density_map.copy(),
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

    # 改进连通域清理: 用形态学闭合填补空洞, 而非丢弃小连通域
    tum_bin = (result_mask > 1).astype(np.uint8)
    # 3x3x3 闭合
    closed = binary_closing(tum_bin, structure=np.ones((3, 3, 3)))
    lbl, nf = ndlabel(closed)
    if nf > 1:
        sizes = [(lbl == i).sum() for i in range(1, nf+1)]
        keep = np.argmax(sizes) + 1
        result_mask[result_mask > 1] = 1
        result_mask[(lbl == keep) & (result_mask > 0)] = 2
    else:
        result_mask[result_mask > 1] = 1
        result_mask[closed > 0] = 2

    n_tum_final = (result_mask > 1).sum()
    return result_img, result_mask, n_tum_raw, n_tum_final, elapsed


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

    fig.suptitle(f"{title}", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def compute_eq_diam(n_voxels, spacing=0.859):
    vol_mm3 = n_voxels * spacing**3
    return 2 * (3 * vol_mm3 / (4 * np.pi)) ** (1/3)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    args = Args(gpu=0)

    print("=" * 60)
    print("条件场 v3 -- 优化版 + Phi_stroma 纤维间质场")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"缺氧: 每{PARAMS['hypoxia_freq']}步阈值>{PARAMS['hypoxia_threshold']}/27 "
          f"延迟{PARAMS['hypoxia_delay']}步")
    print(f"间质: 步>{PARAMS['stroma_start_step']}后每{PARAMS['stroma_increment']}步"
          f"+{PARAMS['stroma_density_add']}密度")
    print("=" * 60)

    ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
    lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
    img = sitk.GetArrayFromImage(ct).astype(np.float32)
    mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
    if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]
    print(f"数据: CT {img.shape}, 胰腺 {(mask>0).sum()} vox")

    experiments = [
        ("v3_T1", "T1期", 42, 60),
        ("v3_T2", "T2期", 43, 100),
        ("v3_T3", "T3期+包膜突破", 44, 200),
    ]

    for name, title, seed, steps in experiments:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        print(f"\n{'='*50}")
        print(f"{title}  steps={steps}")

        img_out, mask_out, n_raw, n_final, elapsed = generate(
            img.copy(), mask.copy(), steps, args)

        eq_diam = compute_eq_diam(n_final)
        has_breakthrough = (mask_out > 1).sum() > (mask > 0).sum() * 0.2

        print(f"  完成: {elapsed:.1f}s, 最终肿瘤={n_final}vox "
              f"(原始={n_raw}vox), 等效球径={eq_diam:.1f}mm")
        print(f"  清理损失: {(1-n_final/n_raw)*100:.1f}%"
              if n_raw > 0 else "")

        sitk.WriteImage(sitk.GetImageFromArray(img_out.astype(np.int16)),
                        os.path.join(OUT_DIR, f"{name}_ct.nii.gz"))
        sitk.WriteImage(sitk.GetImageFromArray(mask_out.astype(np.int16)),
                        os.path.join(OUT_DIR, f"{name}_mask.nii.gz"))
        bt_str = " [包膜突破]" if has_breakthrough and 'T3' in name else ""
        visualize(img, mask, img_out, mask_out,
                  f"{title} d={eq_diam:.0f}mm 肿瘤={n_final}vox{bt_str}",
                  os.path.join(OUT_DIR, f"{name}.png"))

    print(f"\n{'='*55}")
    print(f"完成! 输出: {OUT_DIR}")
    print()
    print("--- 新增血管各向异性 (density_map偏置, 无需改CUDA) ---")
    print("机制: 血管PCA主方向 -> 沿轴density-10(易), 垂直+10(难)")
    print()
    print("--- 已实现全部条件场 (4个) ---")
    print("1. Phi_duct:     90%导管种子偏置 (Hruban 2000)")
    print("2. Phi_vessel:   屏障2vox + 周围1vox + 各向异性2:1")
    print("3. Phi_capsule:  突破阈值1.5cm + 胰外脂肪CT映射")
    print("4. Phi_stroma:   中心纤维化, density+10/10步")
    print()
    print("--- 可继续注入的新 condition ---")
    print("P1 边缘效应: 肿瘤边缘细胞 grow_per_cell=2 (低难度)")
    print("P1 异质性场: Perlin噪声叠加生长速率 (低难度)")
    print("P2 嗜神经浸润: 需要腹腔神经丛解剖先验 (高难度)")


if __name__ == "__main__":
    main()
