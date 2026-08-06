# 条件场构建报告：从原始 CT 到场

## 概述

我们在 CA 框架中构建了 4 个条件场 + 1 个病患因素层。所有场从原始 CT 出发，经过几何变换与统计计算得到，在 CA 开始前预计算，生长过程中只做查表。

---

## 1. 基础解剖场（Anatomy Field）

**代码位置：** `Tumor_Synthesis/utils.py` → `compute_anatomy_field()`
**输入：** 裁剪后的 CT 体素块、器官 Mask
**输出：** 三值场（0=正常组织, 1=导管, 2=血管）

```
field[x] = 
    1  if organ_region && HU ∈ (10, 60)   # 导管：低密度管状结构
    2  if organ_region && HU ∈ (180, 160) # 血管：高密度增强结构
    0  otherwise
```

**原理：** 胰腺导管在 CT 上呈现低密度（CT 值 10-60 HU），增强血管呈现高密度（>180 HU）。这是一个阈值分割，不是形态学检测——不保证检出的结构是管状的，但作为 CA 的粗粒度先验足够。

**使用：** 导管区域用于种子初始化偏置（90% 概率落在导管附近）；血管区域作为后续距离场和密度调整的输入。

---

## 2. 胰腺边界距离场（Pancreas SDF）

**代码位置：** `run_fields_v3.py` → `compute_fields()`
**输入：** 胰腺二值 Mask
**输出：** 带符号距离场（正=胰腺内部, 负=外部）

```
inside  = distance_transform_edt(pancreas_mask)
outside = distance_transform_edt(~pancreas_mask)
sdf[x]  = inside[x] - outside[x]
```

**原理：** 用欧几里得距离变换计算每个体素到胰腺边界的最短距离。SDF > 0 表示在胰腺内，SDF < 0 表示在胰腺外，SDF ≈ 0 表示在边界附近。

**使用：** 构建包膜场（capsule_zone = |SDF| ≤ 1 voxel，outside_zone = SDF < -1 voxel）。

---

## 3. 密度场（Density Map）

**代码位置：** `run_fields_v3.py` → `compute_fields()`
**输入：** 裁剪后 CT、胰腺 Mask
**输出：** 3 级离散密度场（100/120/140/160）

```
density[x] = 
    100  if HU ∈ [100, 120)  # 低密度 → 生长概率 100%
    120  if HU ∈ [120, 140)  # 中密度 → 生长概率 30%
    140  if HU ∈ [140, 160)  # 高密度 → 生长概率 10%
    160  if HU ≥ 160         # 不可生长（血管/边界层）
```

**原理：** 胰腺组织的 CT 值范围约 100-160 HU。低于 120 的为脂肪浸润区（阻力小），120-140 为正常实质（中等阻力），140-160 为纤维化区（阻力大），≥160 为血管或致密结缔组织（不可穿透）。

**使用：** 该密度场作为 CUDA kernel 中 `check_tissue()` 函数的直接输入，控制每个邻居位置是否可被肿瘤占据。

**叠加的场修改：**

| 条件 | 修改 | 效果 |
|------|------|------|
| 血管壁（dist ≤ 2 vox） | density = 140 | 生长概率 10% |
| 血管周围（dist ≤ 3 vox） | density = 120 | 生长概率 30% |
| 包膜区（SDF ≤ 1 vox） | density = 140 | 难以突破 |
| 胰腺外部（SDF < -1 vox） | density = 100 | 突破后快速生长 |
| 血管各向异性 | density ± 10 | 轴向易/径向难 |

---

## 4. 血管各向异性场（Vessel Anisotropy）

**代码位置：** `run_fields_v3.py` → `add_vessel_anisotropy()`
**输入：** 血管二值 Mask、器官 Mask
**输出：** 修改后的 density_map（血管周围体素密度值沿轴向降低、垂直升高）

```
1. 血管坐标 PCA → 主方向 vessel_axis
2. 对每个血管周围体素：
   offset = 该体素 - 最近血管点
   axial_proj   = |dot(offset/|offset|, vessel_axis)|
   radial_proj  = 1 - axial_proj
   density += -10 × axial_proj + 10 × radial_proj
   density  = clamp(density, 100, 160)
```

**原理：** PDAC 包绕血管时沿血管长轴扩散速度快，径向穿透速度慢（约 2:1）。PCA 给出血管集群的主方向，沿该方向的体素获得 density 减量（易生长），垂直方向获得增量（难生长）。

**注意：** 这是一个全局 PCA，对于弯曲血管或多分支血管，全局方向不能代表局部方向。在血管分叉处，各向异性场的方向可能与实际血管方向不一致。

---

## 5. 包膜场（Capsule Field）

**代码位置：** `run_fields_v3.py` → `check_breakthrough()`
**输入：** 胰腺 SDF、肿瘤状态、密度场
**输出：** 包膜突破标志位 + 场状态更新

```
检测条件：
    肿瘤直径 ≥ 18 voxels（≈1.5cm, Provenzano 2008）
    AND 肿瘤接触包膜区（SDF ≤ 1 voxel）

触发后动作：
    density[capsule_zone]  = 100  # 包膜区降为低阻力
    density[outside_zone]  = 100  # 外部降为低阻力
    capsule_zone 标志位 = False  # 只触发一次
```

**原理：** 包膜突破是 T3 分期的标志。肿瘤需要积累足够的体积（~1.5cm）才能分泌足量 MMP 降解包膜胶原。突破后，肿瘤进入胰周脂肪（CT 值 ≈ -50 ± 30 HU），阻力骤降，生长加速。

---

## 6. 纤维间质场（Stroma Field）

**代码位置：** `run_fields_v3.py` → `grow_with_fields()`
**输入：** 当前肿瘤状态、密度场
**输出：** 动态更新的 density_map

```
每 10 步检查一次：
    对 state ≥ 7 的成熟肿瘤细胞：
        density[mature] = min(density + 10, 140)
```

**原理：** PDAC 的特征性促纤维增生反应（desmoplasia）使肿瘤中心区域逐步硬化。模拟方式是在 CA 过程中动态升高已生长区域的密度值，使中心区域越来越"硬"，形成"硬核-软边"的典型 PDAC 影像学特征。

**注意：** 这是唯一一个**动态场**——它不是在 CA 开始前预计算的，而是在生长过程中每 N 步更新一次。

---

## 7. 病患因素层（Patient Factors）

**代码位置：** `run_fields_v3.py` → `compute_patient_multiplier()`
**输入：** patient_info dict（age, sex, smoker, bmi, diabetes）
**输出：** grow_per_cell 乘数

```
multiplier = Π RR_i
grow_per_cell = ceil(multiplier)
```

| 因素 | RR | 来源 |
|------|-----|------|
| 年龄 | 每10岁偏离中位70y ± 30% | SEER 2018 |
| 性别(男) | 1.2 | ACS 2025 |
| 吸烟 | 2.0 | ACS 2025 |
| 肥胖(BMI≥30) | 1.2 | Renehan 2008 |
| 糖尿病 | 1.5 | Bosetti 2014 |

**原理：** CA 步内每个细胞的生长尝试次数（grow_per_cell）与综合风险乘数成正比。高风险患者肿瘤在相同步数下长得更大。

---

## 场之间的关系总图

```
原始 CT
   │
   ├─ HU 阈值 10-60  → 导管场       → 种子偏置 (90%)
   │
   ├─ HU 阈值 >180   → 血管 Mask    → 距离场
   │                                     ├─ 血管壁 (1-2 vox) → density=140
   │                                     ├─ 周围区 (3 vox)   → density=120
   │                                     └─ 各向异性          → density±10
   │
   ├─ 密度量化         → density_map  → CA check_tissue()
   │
   └─ SDF              → 包膜场       → 突破检测
                                          ├─ 突破前: capsule_zone=140
                                          └─ 突破后: 全部降为100
```

所有场都服务于一个目的——修改 CA 的局部生长概率 `P(x → neighbor)`，让各向同性的随机游走变成受解剖结构引导的定向生长。
