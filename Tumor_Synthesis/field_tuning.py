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
                              amp=0.15, sigma=1.0, seed=0):
    """边界浸润扰动：在胰腺边界带加空间高频小扰动（模拟浸润性不规则边界）。

    desmoplasia 使 PDAC 呈"不规则低密度区"而非清晰结节（Hepatogastroenterology
    1996: 平扫仅45%可见肿块）——边界应是起伏的浸润前沿，不是光滑球面。
    """
    rng = np.random.default_rng(seed)
    # 胰腺边界带（SDF < 3 vox）
    d_in = distance_transform_edt(~pancreas_mask)
    boundary_band = (d_in <= 3) & pancreas_mask
    if not boundary_band.any():
        return R_img
    # 平滑高频噪声（空间尺度 ~1-2 vox 的起伏）
    noise = rng.normal(0, 1, R_img.shape).astype(np.float32)
    noise = gaussian_filter(noise, sigma=sigma)
    # 归一化到 [-1, 1]
    noise = noise / (np.abs(noise).max() + 1e-6)
    R_img = R_img.copy()
    R_img[boundary_band] += amp * noise[boundary_band]
    # 边界带内 clamp 到合理范围
    R_img[boundary_band] = np.clip(R_img[boundary_band], 0.05, 0.95)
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


def tune_pdac_fields(R_img, excluded, pancreas_mask, duct_mask,
                     upstream_dir, boundary_amp=0.35, axial_along=-0.30,
                     axial_perp=0.05, seed=0):
    """总入口：按文献形态学先验调优阻力场。返回 (R_img, excluded, tuning 记录)。"""
    tuning = {}
    # 1. 浸润性边界（surface_irr↑）
    R_img = add_infiltrative_boundary(R_img, pancreas_mask, amp=boundary_amp, seed=seed)
    tuning['boundary_amp'] = boundary_amp
    # 2. 上游轴向引导（elongation 适度↑）
    R_img = add_ductal_axial_bias(R_img, pancreas_mask, duct_mask,
                                  upstream_dir, along=axial_along, perp=axial_perp)
    tuning['axial_along'] = axial_along
    # 3. 紧凑度：由调用方调 w_P（kernel 方向惯性权重）实现，这里记录
    tuning['compactness_note'] = 'reduce w_P (pressure weight) in CA score'
    return R_img, excluded, tuning
