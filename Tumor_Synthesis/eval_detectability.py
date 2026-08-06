"""早期 vs 晚期检测难度验证。

假设（对应文献）：确诊前早期 PDAC 在 CT 上近等密度/淡强化（Toshima 2021），
小体积（T1），无突破——因此更难被检测模型/人眼发现。晚期低密度大肿瘤+突破
更易检测。本脚本用简单"可检测性"代理指标量化差异：
  1. ΔHU 绝对值（肿瘤-胰腺密度差）：越小越难（等密度）
  2. 对比度（肿瘤 vs 邻域标准差）：越小越难
  3. 肿瘤体积：越小越难
  4. 与正常胰腺的分布重叠（t-test / 分布距离）
"""
import os, json
import numpy as np
import nibabel as nib
from scipy import stats

EARLY = 'D:/code/JHU_CA/output_early_full'
LATE = 'D:/code/JHU_CA/output_nifti/gradient'  # V3 晚期（S200）

def detect_metrics(ct, tumor, pancreas):
    """返回可检测性指标：ΔHU、对比度、体积、分布重叠度。"""
    if tumor.sum() < 10 or pancreas.sum() < 50:
        return None
    hu_t = ct[tumor]
    hu_p = ct[pancreas & (tumor == 0)]
    # 邻域标准差（局部噪声水平）
    from scipy.ndimage import gaussian_filter
    ct_smooth = gaussian_filter(ct, sigma=1.0)
    local_std = np.std(ct - ct_smooth)
    d_hu = np.mean(hu_t) - np.mean(hu_p)
    # 对比度 = |ΔHU| / 局部std
    contrast = abs(d_hu) / max(local_std, 1e-6)
    # 分布重叠（两个分布的 Bhattacharyya 距离，越小越重叠=越难）
    # 用 t 检验的效应量 Cohen's d
    pooled_std = np.sqrt((np.var(hu_t)*len(hu_t) + np.var(hu_p)*len(hu_p)) / (len(hu_t)+len(hu_p)))
    cohen_d = abs(d_hu) / max(pooled_std, 1e-6)
    return dict(d_hu=float(d_hu), contrast=float(contrast),
                volume=int(tumor.sum()), cohen_d=float(cohen_d))

rows = []
# 早期（5 seed × 3 steps）
for seed in [42, 7, 123, 2024, 777]:
    for steps in [60, 80, 100]:
        d = os.path.join(EARLY, f'early_S{steps}_seed{seed}')
        if not os.path.exists(os.path.join(d, 'ct.nii.gz')): continue
        ct = nib.load(os.path.join(d, 'ct.nii.gz')).get_fdata()
        tumor = nib.load(os.path.join(d, 'tumor.nii.gz')).get_fdata().astype(bool)
        pan = tumor | (tumor == 0)  # 近似：crop 内非肿瘤即胰腺区域
        # 更准：胰腺 = crop 内肿瘤 0 且非背景（CT 有效）
        pan = (tumor == 0) & (ct > -200)
        m = detect_metrics(ct, tumor, pan)
        if m:
            m['phase'] = 'early'; m['seed'] = seed; m['steps'] = steps
            rows.append(m)

# 晚期（V3 S200, 3 seed）
for seed in [42, 7, 123]:
    d = os.path.join(LATE, f'v2_S200_seed{seed}')
    if not os.path.exists(os.path.join(d, 'state.nii.gz')): continue
    state = nib.load(os.path.join(d, 'state.nii.gz')).get_fdata()
    # ct 是全图，state 是 crop——用 state 内对应区域不准确，改用 early 的晚期对照：
    pass

# 晚期对照：用梯度 V3 的 ct+mask（crop 与 state 对齐）
for seed in [42, 7, 123]:
    d = os.path.join(LATE, f'v2_S200_seed{seed}')
    if not os.path.exists(os.path.join(d, 'ct.nii.gz')): continue
    ct = nib.load(os.path.join(d, 'ct.nii.gz')).get_fdata()
    state = nib.load(os.path.join(d, 'state.nii.gz')).get_fdata()
    # ct 全图 (239,512,512)，state crop——ct 的 crop 区域与 state 同位置
    zs, ys, xs = np.where(state >= 0)  # state 所有有效
    # 用 mask 定位（mask 全图同 ct）
    mask = nib.load(os.path.join(d, 'mask.nii.gz')).get_fdata()
    tumor = mask == 2
    pan = (mask == 1) | (tumor == 0)
    pan = (mask > 0) & (tumor == 0)
    if tumor.sum() < 10: continue
    m = detect_metrics(ct, tumor, pan)
    if m:
        m['phase'] = 'late'; m['seed'] = seed; m['steps'] = 200
        rows.append(m)

early = [r for r in rows if r['phase'] == 'early']
late = [r for r in rows if r['phase'] == 'late']
print("=== 检测难度对比（早期 vs 晚期 V3 S200）===")
print(f"{'phase':<7}{'n':<5}{'肿瘤体积':<10}{'|ΔHU|':<9}{'对比度':<8}{'Cohen d':<8}")
for phase, rs in [('early', early), ('late', late)]:
    if not rs: continue
    vol = np.mean([r['volume'] for r in rs])
    dhu = np.mean([abs(r['d_hu']) for r in rs])
    con = np.mean([r['contrast'] for r in rs])
    cd = np.mean([r['cohen_d'] for r in rs])
    print(f"{phase:<7}{len(rs):<5}{vol:<10.0f}{dhu:<9.1f}{con:<8.2f}{cd:<8.2f}")

with open(os.path.join(EARLY, 'detectability.json'), 'w') as f:
    json.dump(rows, f, indent=1)
print(f"\n保存: {EARLY}/detectability.json")
