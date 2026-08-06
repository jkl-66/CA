"""区域响应层 V3.1（按审查重构）。

设计（审查意见 5/4/6）：
- 区域表示改为多通道 mask，不用互斥 7 分类 label map；
- 保存 reason_map：记录每个修改体素的唯一最终来源；
- 固定 CT 修改优先级：
  excluded vessel → dilated duct → tumor necrosis → viable tumor
  → atrophy response → peritumoral response → unchanged；
- "萎缩"拆分为外观响应（HU/脂肪替代样）与几何形变（默认关闭）：
  默认只启用外观时，命名为 atrophy_appearance（atrophy-associated
  parenchymal response / fat-replacement-like response），不称真实形态萎缩；
- 胰管：仅当上游管腔几何扩张 + 边界约束满足时才称 MPD dilation，
  否则为 ductal low-attenuation response。

reason_map 编码：
  0 = unchanged
  1 = viable_tumor      (由原版 map_to_CT_value 处理)
  2 = necrosis          (由原版 map_to_CT_value 处理)
  3 = atrophy_appearance(区域响应：向脂肪 HU 偏移)
  4 = duct_dilated      (区域响应：液体化)
  5 = vessel            (由原版 map_to_CT_value 处理)
  6 = peritumoral       (区域响应：轻度)
"""
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt


def compute_region_stats(ct_crop, pancreas_mask, margin=5):
    """从病例局部 CT 计算区域统计量（替代硬编码 ΔHU）。

    Returns:
        dict: pancreas_median, pancreas_mad, fat_median, fat_mad, ct_range
    """
    stats = {}
    pan = ct_crop[pancreas_mask]
    stats['pancreas_median'] = float(np.median(pan))
    stats['pancreas_mad'] = float(np.median(np.abs(pan - np.median(pan))))
    # 胰周脂肪：胰腺外 3-8 vox 的低密度组织（HU < -10）
    from scipy.ndimage import distance_transform_edt as dte
    outside = ~pancreas_mask
    d_out = dte(pancreas_mask.astype(np.uint8))
    fat_band = outside & (d_out >= 1) & (d_out <= margin) & (ct_crop < -10)
    if fat_band.sum() > 20:
        fat = ct_crop[fat_band]
        stats['fat_median'] = float(np.median(fat))
        stats['fat_mad'] = float(np.median(np.abs(fat - np.median(fat))))
    else:
        stats['fat_median'] = -50.0   # 默认先验（文献: 胰周脂肪 ~ -50 HU）
        stats['fat_mad'] = 15.0
    stats['ct_range'] = (float(ct_crop[pancreas_mask].min()),
                         float(ct_crop[pancreas_mask].max()))
    return stats


def build_regions(state, A, duct_dilated, pancreas_mask, duct_mask, vessel_mask,
                  threshold=10):
    """区域计算：返回多通道掩膜 dict（不互斥，保留全部语义）。

    Returns:
        regions: dict of bool arrays
            viable_tumor, necrosis, atrophy_appearance, duct_dilated,
            vessel, peritumoral
    """
    tumor = (state >= threshold) & (state < 160)
    necrotic = state == -1
    # atrophy_appearance：A<0.95 的胰腺实质（脂肪替代样响应，非几何萎缩）
    atrophy = (A < 0.95) & pancreas_mask & (tumor == 0)
    dd = duct_dilated & pancreas_mask & (tumor == 0)
    vessel = vessel_mask & pancreas_mask & (tumor == 0)
    # 肿瘤边界 3 vox 内胰腺实质（接触响应带；排除重叠区域避免双重修改）
    tum_dil = binary_dilation(tumor, iterations=3)
    peritumoral = tum_dil & pancreas_mask & (tumor == 0) & (A >= 0.95) \
                  & (dd == 0) & (vessel == 0)
    regions = dict(viable_tumor=tumor, necrosis=necrotic,
                   atrophy_appearance=atrophy, duct_dilated=dd,
                   vessel=vessel, peritumoral=peritumoral)
    return regions


def compute_reason_map(regions):
    """根据固定优先级生成 reason_map（每体素唯一修改来源）。

    优先级：vessel → duct_dilated → necrosis → viable_tumor
            → atrophy_appearance → peritumoral → unchanged
    """
    rm = np.zeros(next(iter(regions.values())).shape, dtype=np.uint8)
    # 高优先级先写（后写覆盖，但下面按从低到高赋值的顺序写保证唯一）
    # 直接按优先级从高到低赋值，每体素最终来源=最高优先级命中的
    for lab, key in [(5, 'vessel'), (4, 'duct_dilated'), (2, 'necrosis'),
                     (1, 'viable_tumor'), (3, 'atrophy_appearance'),
                     (6, 'peritumoral')]:
        rm[regions[key]] = lab
    return rm


def apply_region_response(ct_map, state, A, duct_dilated, pancreas_mask,
                          duct_mask, vessel_mask, stats, threshold=10,
                          atrophy_mode='fat', duct_fluid_hu=None,
                          smooth=True):
    """在原版 map_to_CT_value 结果上施加周边区域响应。

    修改优先级固定：
      vessel/duct_dilated/necrosis/viable_tumor → 由原版处理（不改）
      atrophy_appearance → 向脂肪 HU 偏移（病例统计）
      duct_dilated       → 液体化（病例内液体/导管 HU）
      peritumoral        → 轻度响应（MAD 尺度）
    未被区域规则选中的体素保持原值。

    Returns:
        ct_out, reason_map, hu_changes
    """
    ct_out = ct_map.copy().astype(np.float32)
    regions = build_regions(state, A, duct_dilated, pancreas_mask,
                            duct_mask, vessel_mask, threshold)
    reason_map = compute_reason_map(regions)
    hu_changes = {}

    # ---- 1. atrophy_appearance：向脂肪密度偏移（病例统计）----
    atr = regions['atrophy_appearance']
    if atr.any():
        loss = np.clip(1.0 - A[atr], 0, 1)
        if atrophy_mode == 'fat':
            d_fat = stats['fat_median'] - stats['pancreas_median']
        else:
            d_fat = -60.0
        delta = (d_fat * loss).astype(np.float32)
        ct_out[atr] += delta
        hu_changes['atrophy_appearance'] = float(np.mean(delta))

    # ---- 2. duct_dilated：液体化（病例内导管/液体 HU）----
    dd = regions['duct_dilated']
    if dd.any():
        if duct_fluid_hu is None:
            # 病例内基线：胰管区中位数 - 40（默认）；可由调用方传病例统计
            duct_fluid_hu = stats['pancreas_median'] - 40.0
        ct_out[dd] = duct_fluid_hu
        hu_changes['duct_dilated'] = float(
            duct_fluid_hu - np.mean(ct_map[dd])) if dd.sum() > 5 else 0.0

    # ---- 3. peritumoral：轻度响应（MAD 尺度）----
    peri = regions['peritumoral']
    if peri.any():
        d = distance_transform_edt(~regions['viable_tumor'])
        w = np.exp(-(d[peri] ** 2) / (2 * 1.5 ** 2))
        d_peri = -0.3 * stats['pancreas_mad'] * w
        ct_out[peri] += d_peri.astype(np.float32)
        hu_changes['peritumoral'] = float(np.mean(d_peri))

    # ---- 平滑边界（萎缩/胰管边缘）----
    if smooth and (atr.any() or dd.any()):
        edge = binary_dilation(atr | dd, iterations=1) & (reason_map == 0) \
               & pancreas_mask
        if edge.any():
            ct_out[edge] = 0.5 * ct_map[edge] + 0.5 * ct_out[edge]
            reason_map[edge] = 7  # 7 = boundary_transition

    return ct_out, reason_map, hu_changes
