"""场调优层（基于文献形态学先验）。

针对形态对比差距（真实 PDAC vs 生成）：
  1. surface_irr 0.25→0.38：真实 PDAC 边界 ill-defined/irregular
     （137例队列 p=0.01, Pol J Radiol 2024）——浸润性前沿。实现：在胰腺
     边界/肿瘤可及区加空间高频扰动，模拟浸润性毛刺。
  2. convexity 0.72→0.94：真实更紧凑（desmoplasia 实性硬结，边界模糊
     而非多分叶）。实现：降低压力场方向惯性权重 w_P（减少细长分叶）+ 
     提高边界场 w_B（贴胰腺形状）。
  3. elongation 2.2→适度 4-6：胰管阻塞→上游扩张伴纤维化（J Hepatobiliary
     Pancreat Sci 2016），肿瘤沿上游方向略延伸。实现：阻力场沿胰腺长轴
     上游方向轻度各向异性（不追求 elongation=23，那含胰管/噪声高估）。

所有调优参数是 simulation params，非医学常量。
"""
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt


def add_infiltrative_boundary(R_img, pancreas_mask, tumor_init=None,
                              amp=0.20, sigma=1.0, seed=0):
    """浸润前沿扰动：在胰腺内加空间起伏（模拟浸润性不规则边界）。

    修正（第二轮调优）：扰动作用于**整个胰腺内**而非仅边界带——浸润性
    生长是肿瘤边缘的毛糙指状突起（desmoplasia 抹平为不规则低密度区），
    肿瘤在生长中沿阻力场的空间起伏处形成不规则前沿。

    文献：ill-defined irregular margin 指向 PDAC（137例 p=0.01,
    Pol J Radiol 2024）；真实小肿瘤 surface_irr=0.38±0.03 vs 我们 0.26。
    """
    rng = np.random.default_rng(seed)
    # 平滑高频噪声（空间尺度 ~1-2 vox 的起伏），作用于整个胰腺内
    noise = rng.normal(0, 1, R_img.shape).astype(np.float32)
    noise = gaussian_filter(noise, sigma=sigma)
    # 归一化到 [-1, 1]
    noise = noise / (np.abs(noise).max() + 1e-6)
    R_img = R_img.copy()
    R_img[pancreas_mask] += amp * noise[pancreas_mask]
    R_img[pancreas_mask] = np.clip(R_img[pancreas_mask], 0.05, 0.95)
    return R_img


def add_ductal_axial_bias(R_img, pancreas_mask, duct_mask, upstream_dir,
                          along=-0.15, perp=0.05):
    """导管/上游轴向各向异性：沿胰腺长轴上�方向阻力略降（肿瘤沿上游延伸）。

    对应：胰管阻塞 → 上游实质纤维化+萎缩（J Hepatobiliary Pancreat Sci
    2016），肿瘤沿上游方向轻度延伸。幅度克制（elongation 目标 4-6，不追
    真实 mask 的 23——那含胰管/切片噪声高估）。
    """
    if not duct_mask.any():
        return R_img
    # 每个胰腺体素：沿上游方向的投影
    coords = np.argwhere(pancreas_mask)
    c_pan = coords.mean(0)
    # 相对胰腺质心的上游投影（有符号）
    proj = (coords - c_pan) @ upstream_dir
    proj_n = proj / (np.abs(proj).max() + 1e-6)  # [-1, 1]
    # 上游端（proj>0）阻力略降，下游端略升 → 肿瘤向上游延伸
    bias = np.zeros(R_img.shape, dtype=np.float32)
    bias[coords[:, 0], coords[:, 1], coords[:, 2]] = (
        along * proj_n + perp)
    R_img = R_img.copy()
    R_img[pancreas_mask] += bias[pancreas_mask]
    R_img[pancreas_mask] = np.clip(R_img[pancreas_mask], 0.05, 0.95)
    return R_img


def detect_major_vessels(vessel_mask, n_major=2):
    """主血管检测：保留最大 n 个 3D 连通域（SMA/SMV），过滤分散小血管/钙化。

    文献：血管侵犯围绕主血管（SMA/SMV），分散小血管不是包绕对象。
    """
    from scipy.ndimage import label as ndlabel
    lbl, nf = ndlabel(vessel_mask.astype(np.uint8))
    if nf == 0:
        return vessel_mask.copy()
    sizes = [(lbl == i).sum() for i in range(1, nf + 1)]
    order = np.argsort(sizes)[::-1][:n_major]
    major = np.zeros_like(vessel_mask)
    for i in order:
        major[lbl == (i + 1)] = True
    return major


def add_perivascular_channel(R_img, vessel_mask, pancreas_mask,
                             ring=4, attract=0.10, factor=0.55):
    """神经丛通道场：主血管周围神经丛区（吸引 + 低阻力）。

    文献（已核验）：
      - PNI 是 Schwann 细胞主动趋化（He 2025），非被动滑行 → 吸引项
      - TRIANGLE 区域阳性率 31-56%（Oliveira 2026）→ 权重依据
      - 血管 lumen 保持硬排除（真实：晚期才闭塞）

    实现：主血管 dilation ring → 神经丛区
      - score 吸引项 +attract（在 CA score 中体现，见 run_interaction_v2）
      - 阻力 × factor（低阻力通道）
    注意：神经丛通道比"3mm 环带"更宽（神经丛束空间），但收窄到主血管。
    """
    from scipy.ndimage import binary_dilation
    major = detect_major_vessels(vessel_mask, n_major=2)
    peri = binary_dilation(major, iterations=ring) & (major == 0)
    peri &= pancreas_mask
    if not peri.any():
        return R_img, peri, attract
    R_img = R_img.copy()
    R_img[peri] *= factor
    R_img[peri] = np.clip(R_img[peri], 0.05, 0.95)
    return R_img, peri, attract


def tune_pdac_fields(R_img, excluded, pancreas_mask, duct_mask,
                     upstream_dir, vessel_mask=None, boundary_amp=0.20,
                     axial_along=-0.30, axial_perp=0.05, peri_ring=4,
                     peri_factor=0.55, peri_attract=0.10, seed=0):
    """总入口：按文献形态学先验调优阻力场。返回 (R_img, excluded, tuning 记录)。"""
    tuning = {}
    # 1. 浸润性边界（surface_irr↑）
    R_img = add_infiltrative_boundary(R_img, pancreas_mask, amp=boundary_amp, seed=seed)
    tuning['boundary_amp'] = boundary_amp
    # 2. 上游轴向引导（elongation 适度↑）
    R_img = add_ductal_axial_bias(R_img, pancreas_mask, duct_mask,
                                  upstream_dir, along=axial_along, perp=axial_perp)
    tuning['axial_along'] = axial_along
    # 3. 神经丛通道（主血管周围：吸引 + 低阻力）
    peri_mask = None
    if vessel_mask is not None:
        R_img, peri_mask, attract = add_perivascular_channel(
            R_img, vessel_mask, pancreas_mask, ring=peri_ring, factor=peri_factor)
        tuning['peri_ring'] = peri_ring
        tuning['peri_factor'] = peri_factor
        tuning['peri_attract'] = peri_attract
    # 4. 紧凑度：由调用方调 w_P（kernel 方向惯性权重）实现，这里记录
    tuning['compactness_note'] = 'reduce w_P (pressure weight) in CA score'
    tuning['peri_mask'] = peri_mask  # 供 run_interaction_v2 加吸引项
    return R_img, excluded, tuning
