# 原版对齐重构 —— 区域响应层确认文档

> 目标（用户要求）：**生成逻辑保持原版 Pixel2Cancer 不变，只替换区域计算方式
> 和周边区域响应**。本文档确认重构后的架构与验证结果。

## 1. 架构：原版不可变基线 + 区域响应层

```
原版 Pixel2Cancer（不可变，逐行一致）
  grow_tumor_original()   ← MrGiovanni 官方 CA 生长 + death（无 hypoxia）
  Quantify()              ← 密度分级
  map_to_CT_value()       ← 肿瘤区纹理乘性降密度（difference_1=uniform(65,145)）

新增区域层（gen_region_v2.py / region_response.py）
  compute_region_stats()  ← 病例局部 CT 统计（胰腺/脂肪中位数-MAD）
  build_regions()         ← 7 类区域标签：tumor/necrotic/atrophy/
                            duct_dilated/vessel/peritumoral/unchanged
  apply_region_response() ← 在原版 CT 映射结果上附加周边响应
  可选几何形变            ← enable_deformation=False（默认关闭）
```

## 2. 回答用户问题

### Q1: "降密度直接硬编码？"
- 原版 `map_to_CT_value` 本身就是经验参数（`difference_1 = uniform(65,145)`）；
- 我们新的**周边响应**（萎缩）不再硬编码：`ΔHU_atrophy = fat_median - pancreas_median`
  （从病例局部 CT 计算），文献值仅作默认先验。

### Q2: "organ 没有形变吗？仅 HU 变化？"
- 默认：仅 HU 变化（萎缩向脂肪、胰管液体化、接触带轻度）；
- 可选几何形变层已实现（`build_deformation_and_apply`）：肿瘤膨胀推挤 +
  萎缩收缩位移场，输出 displacement/Jacobian/fold 检查；
- **明确边界**：目前只有胰腺局部位移有证据；其他器官（十二指肠/血管等）
  无 segmentation 与生物力学约束，不做形变声称。

### Q3: "和 pixel2cancer 原版不一样？"
- **CA 生长、Quantify、map_to_CT_value 与原版逐行一致**（gen_region_v2 内
  复制 grow_tumor_original，逐行对照官方源码）；
- 差异只在：区域计算方式（7 类区域）+ 周边区域响应（萎缩/胰管/接触带）；
- 肿瘤区 ΔHU=0（由原版 map_to_CT_value 处理，区域层不重复修改）。

## 3. 验证结果（region_S60_seed42）

| 区域 | 体素 | ΔHU mean | 非零% |
|------|------|----------|-------|
| unchanged（未修改） | 768,118 | **0.0000** | 0.0% |
| tumor（原版处理） | 2,237 | 0.00 | 0.0% |
| necrotic（原版处理） | 158 | 0.00 | 0.0% |
| atrophy（萎缩） | 442 | **-11.04** | 100% |
| duct_dilated（胰管扩张） | 30,336 | +8.94 | 99.2% |
| peritumoral（接触带） | 790 | **-6.21** | 100% |

**关键判据**：
1. ✅ 未修改区 max|ΔHU| = 0.0000（背景/未涉及胰腺完全不动）
2. ✅ 被修改体素 100% 落在区域标签内（31626/31626，每个修改有原因）
3. ✅ 肿瘤区 ΔHU=0（原版 map_to_CT_value 负责，区域层不重复）
4. ⚠️ 原版 GPU kernel 用 `clock64()` 作随机种子 → **原版本身不可逐体素复现**
   （非确定性是原版特性，非 bug）

## 4. 几何形变层（可选，默认关闭）

```
enable_deformation=False → deformation=None（不影响默认结果）
enable_deformation=True  → displacement_max=0.85vox
                           Jacobian ∈ [0.47, 1.74]
                           fold_frac = 0.0%（无折叠，物理有效）
```

## 5. 输出

```
output_region_v2/region_S{60,100}_seed{42,7}/
  ct.nii.gz          原版映射 + 区域响应
  ct_original.nii.gz 纯原版 map_to_CT_value（对照）
  state.nii.gz       原版 CA state
  mask.nii.gz        肿瘤 mask
  labels.nii.gz      7 类区域标签（每体素修改原因）
  A.nii.gz           上游萎缩场
  dilated_duct.nii.gz 胰管扩张区
region_summary.json  4 组统计（tumor/nec/atrophy/duct + ΔHU）
```

## 6. 下一步

1. 用 region 版重跑早期表型数据集（原版 CA + 区域响应，替代 run_bidirectional）；
2. 跨病例验证区域统计（多例 TCIA/MSD）；
3. 几何形变开启后与仅 HU 版本并行对比。
