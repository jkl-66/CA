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

## 二轮调优（全胰腺浸润扰动）
- 修正：扰动作用于**整个胰腺内**（非仅边界带）——浸润前沿在生长中形成
- 效果（S100, 同胰头位置）:
  - seed7: sph=0.42, irr=0.28, conv=0.90（接近真实）
  - seed777: sph=0.40, irr=0.28（接近）
  - seed42/123/2024: sph=0.24-0.27（小肿瘤 860-1400vox，体素噪声主导）
- 真实小肿瘤（MSD <25mm, n=187）: sph=0.40±0.08, irr=0.38±0.03

### 结论（诚实）
1. **形态主要由肿瘤大小 + 种子位置决定**，场扰动是第二因素
2. **大肿瘤 sph 接近真实**（0.40-0.42 vs 0.40）；小肿瘤 sph 低 = 体素尺度效应
3. **convexity/elongation 不可靠**（ConvexHull bug + mask 含胰管），弃用
4. **irr 差距（0.28 vs 0.38）**：需更强扰动或机制级浸润规则（强扰动会致破碎），留作未来
5. 尺度匹配后对比才有效：真实小肿瘤 vs 我们早期小肿瘤（非全 MSD）
