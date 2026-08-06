# PDAC 宿主响应表型生成器 —— 完整逻辑报告

> 定位：**Host-Response-Aware PDAC Phenotype Generator**
> 一句话：在完全保留 Pixel2Cancer 肿瘤生长基线的基础上，将肿瘤 mask 转换为
> 结构化区域状态，生成 PDAC 特异的胰腺实质、主胰管与肿瘤周边响应，形成包含
> 病灶本身与相关间接征象的早期困难表型。

---

## 一、问题定义

**目标**：生成确诊前（pre-diagnostic）PDAC 的 CT 表型——不仅是肿瘤本身，
还包括肿瘤引起的**宿主伴随征象**（上游实质萎缩外观、胰管液体化、接触带响应）。

**为什么难**：
- 真实早期 PDAC 在 CT 上近等密度、小体积、间接征象为主（Gonda 2024: 萎缩 26.6%、
  胰管扩张 11.3%，确诊前 2.7/1.1 年）；
- 训练早期筛查 AI 缺乏足够"早期+间接征象"标注数据；
- 需要**可解释、可追踪**的生成逻辑（每个体素修改有原因）。

**约束**（审查确认）：生成逻辑必须与 Pixel2Cancer 原版一致（可复现），
只替换"区域计算方式"与"周边区域响应"。

---

## 二、方法逻辑链条（三层）

```
┌─────────────────────────────────────────────────────────────┐
│ 第 1 层：原版 Pixel2Cancer 基线（不可变, P2C-Exact）          │
│   grow_tumor_original()  ← 官方 CA 生长 + death（逐行一致）   │
│   Quantify()             ← 密度分级                          │
│   map_to_CT_value()      ← 肿瘤区纹理乘性降密度               │
│   输出：肿瘤 state + 肿瘤区 CT                               │
├─────────────────────────────────────────────────────────────┤
│ 第 2 层：区域计算抽象                                        │
│   build_regions()        ← 多通道 mask（不互斥）：            │
│     viable_tumor / necrosis / atrophy_appearance /           │
│     duct_dilated / vessel / peritumoral                      │
│   compute_region_stats() ← 病例内统计（胰腺/脂肪 median-MAD） │
│   compute_reason_map()   ← 固定优先级：                      │
│     vessel→duct→necrosis→viable→atrophy→peri→unchanged       │
├─────────────────────────────────────────────────────────────┤
│ 第 3 层：宿主响应 + 可选形变                                  │
│   apply_region_response() ← 在原版 CT 上附加：                │
│     萎缩外观：ΔHU = fat_median - pancreas_median（病例内）    │
│     胰管：液体化 = 导管基线 - 40（病例内）                    │
│     接触带：-0.3 × pancreas_MAD（轻度）                      │
│   build_deformation_and_apply() ← 可选几何形变（默认关闭）     │
└─────────────────────────────────────────────────────────────┘
```

**关键点**：宿主响应发生在**肿瘤生长完成之后**（post-hoc），不反过来改变 CA。
这是诚实的定位——是 "Host-response-aware phenotype synthesis"，不是双向交互场。

---

## 三、早期表型采样器（E0-E4）

审查意见：真实早期病例存在**多个表型分支**，不是固定"肿瘤+萎缩+扩张"组合。

| 表型 | 肿瘤 | 萎缩外观 | 胰管响应 | 采样概率 |
|------|------|---------|---------|---------|
| E0 occult | 4-6mm 不明显 | 轻微 | 无 | 15% |
| E1 atrophy_dominant | 6-10mm | 强（向脂肪） | 无 | 25% |
| E2 duct_dominant | 6-10mm | 无 | 强（上游液体化） | 25% |
| E3 small_mass | 10-14mm | 轻微 | 轻微 | 30% |
| E4 combined | 8-12mm | 强 | 强 | 5% |

尺寸标注为 **small T1-like mass phenotype**（6-20mm，不称完整 T1 分期）。

---

## 四、生成结果（图）

### 表型总览 `output_early_full/figures/phenotypes_overview.png`
4 行（E0-E3）× 3 列（合成 CT / 区域标注 / 响应场 A）
- E0：无蓝（无胰管），肿瘤极小 → 隐匿型
- E1：黄（萎缩外观）强、无蓝 → 萎缩主导
- E2：蓝（胰管）强、无黄 → 导管主导
- E3：红为主（小肿块）、黄蓝轻微 → 小肿块型

### 体素级证明 `figures/voxel_diff_proof_seed7_S100.png`
4 面板（原始 CT / 合成 CT / diff 热图 / 区域标注）：
diff 显示肿瘤区=0（原版负责）、萎缩/胰管≠0（区域响应）——**真体素修改**。

### 原版 vs region `output_region_v2/figures/original_vs_region_S80_seed7.png`
原版 CT 与 region 版肿瘤区一致，周边（萎缩黄/胰管蓝/接触带绿）为增量。

---

## 五、验证结果

| 验证 | 结果 | 意义 |
|------|------|------|
| region 版 reason_map | unchanged_maxΔ=**0.0000**，修改 100% 有原因 | 修改精确可追踪 |
| 病例内 HU | 萎缩 ΔHU=fat-pan，胰管=基线-40 | 无散落硬编码 |
| 几何形变 | fold=0%（Jacobian∈[0.48,1.71]） | 可选层物理有效 |
| 表型异质性 | 15 组覆盖 E0-E3 | 不固定组合 |
| compare_original_v2 | 原版 comp=1015 vs V2 comp=14 | 连续性提升 |

---

## 六、与 Pixel2Cancer 的差异

| 维度 | Pixel2Cancer | 我们 |
|------|-------------|------|
| 肿瘤生成 | CA + 纹理映射 | **相同**（P2C-Exact 基线） |
| 宿主伴随征象 | 论文明确"尚未模拟"（局灶实质萎缩等） | **新增**：萎缩外观/胰管/接触带 |
| 区域可解释性 | 无区域标签 | reason_map 每体素原因 |
| 病例内统计 | 硬编码 uniform(65,145) | 病例 median-MAD |
| 早期表型 | 无 | E0-E4 采样器 |

---

## 七、诚实边界（不夸大）

1. **双向反馈未实现**：宿主响应不反过来影响 CA 生长（post-hoc）；
2. **萎缩是"外观响应"**：默认只改 HU（脂肪替代样），不是真实几何变薄；
   几何形变需 `enable_deformation=True` + 位移场/Jacobian/厚度验证；
3. **胰管是"液体化"**：上游管腔几何扩张 + 液体填充，中心线拓扑连续性未严格验证；
4. **检测分数是 synthetic visibility proxy**：非医学有效性证明（需冻结检测器评测）；
5. **患者 RR 已移除**：不控制肿瘤形状（仅患者级采样先验）；
6. **坏死**：P2C-Exact（官方 death）与 phenotype 输出分开命名。

---

## 八、下一步（建议）

1. **冻结检测器评测**：3D CNN 检测器，跨病例留出，测早期困难样本敏感度；
2. **多病例扩展**：TCIA/MSD 多例验证病例内统计泛化；
3. **真双向反馈**（如需）：CA block → host update → Quantify 重建 → 下一 block；
4. **几何萎缩**：启用 deformation 时输出局部厚度/体积变化 + Jacobian 检查。

---

## 九、代码与数据位置

```
代码: Tumor_Synthesis/
  gen_region_v2.py   主流程（P2C-Exact + 区域响应）
  region_response.py 区域计算 + reason_map + 病例统计
  phenotypes.py      表型采样器（E0-E4）
  gen_early_full.py  早期表型生成
  mpd_dilation.py    上游胰管液体化
  eval_deformation.py 可选几何形变

数据:
  output_early_full/   15 组表型（ct/tumor/A/dilated_duct + figures/）
  output_region_v2/    region 版（ct/ct_original/reason_map + figures/）

文档:
  docs/v31_refactor_alignment.md    V3.1 重构确认
  docs/early_pdac_signs_report.md   早期征象文献
  docs/pdac_real_morphology_report.md 真实形态学
```
