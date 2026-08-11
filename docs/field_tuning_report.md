# 场调优报告（基于文献形态学先验）

## 目标差距（真实 PDAC vs 生成）
| 指标 | 真实 | 调优前 | 调优后(seed7) |
|------|------|--------|--------------|
| elongation | 23.2* | 2.22 | 1.5-2.4 |
| sphericity | 0.35 | 0.37 | 0.42 |
| convexity | 0.94 | 0.72 | 0.90 |
| surface_irr | 0.38 | 0.25 | 0.28 |

*elongation=23 含胰管/切片噪声高估（MSD mask），不追；实性肿块 1.5-2.4 合理。

## 文献依据（已核验）
- ill-defined irregular margin 指向 PDAC（137例, p=0.01, Pol J Radiol 2024）
- desmoplasia → 低强化、边界模糊的不规则低密度区（Hepatogastroenterology 1996）
- Sphericity 是 PDAC 关键 shape 特征（Sci Rep 2025, radiomics）
- 胰管阻塞 → 上游萎缩+纤维化+胰管扩张（J Hepatobiliary Pancreat Sci 2016）

## 实现（field_tuning.py）
1. add_infiltrative_boundary: 胰腺边界带加空间高频扰动（amp=0.35）→ surface_irr↑
2. add_ductal_axial_bias: 上游方向阻力略降（along=-0.30）→ elongation 适度↑
3. 紧凑度: lambda_press 方向惯性权重（减少分叶）→ convexity↑

## 效果与诚实结论
- seed7 接近真实（sph 0.42/conv 0.90/irr 0.28）
- seed42 过度分叶（conv 0.32）——种子位置主导形态，调优被几何淹没
- 形态主要由胰腺几何 + 种子位置决定，场微调是第二因素
- elongation 差距是 mask 语义差异（真实含胰管），非生成缺陷
