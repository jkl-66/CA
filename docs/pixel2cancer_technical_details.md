# Pixel2Cancer 原版 —— 代码技术细节详解

> 基于 `Tumor_Synthesis/cellular/csrc/cellular.cu` + `generate_tumors.py` + `utils.py`

---

## 一、CUDA Cellular Automaton 内核（核心引擎）

### 文件位置

`Tumor_Synthesis/cellular/csrc/cellular.cu` → `UpdateCellularKernel`

### 数据结构

每个体素（voxel）携带两个状态变量：

```
state[x, y, z]         ∈ ℤ    : 肿瘤细胞数量/密度 (0 ~ threshold+2)
density_state[x, y, z] ∈ ℤ    : 组织密度等级 (100/120/140/160)
```

关键常量：

| 常量 | 值 | 含义 |
|------|-----|------|
| `organ_standard_val` | 0 | 空/正常组织 |
| `organ_hu_lowerbound` | 100 | 低密度阈值 |
| `outrange_standard_val` | 160 | 不可生长（血管/边界） |
| `threshold` | 10 | 肿瘤成熟阈值（一个位置占满） |

### 内核执行逻辑（单步）

每步 CA 做两阶段操作：

```
STAGE 1: GROWTH (flag=false)
对每个 voxel:
    if state == 0 or state >= 160 → 跳过 (空或不可生长)
    
    if state < 5:
        → 增殖期: 自身 state += 1，不向外扩散
        → 生物学含义: 细胞在自身位置分裂，密度增加
    
    if 5 <= state < 10:
        → 扩展期: 自身 state += 1
        → 然后在 3×3×3 邻域中尝试向邻居扩散:
            for each attempt (最多 grow_per_cell 次成功):
                1. 随机选一个邻居 (27等概率)
                2. 边界检查 (check_valid)
                3. mass_effect 检查 (能否侵入血管/边界)
                4. check_tissue 检查 (组织密度是否允许生长)
                5. 目标已满检查 (state >= threshold → 跳过)
                6. 通过 → 目标 state += 1

STAGE 2: DEATH (flag=true, 可选)
对 state == -1 (坏死标记) 的细胞:
    在邻域中找 state == threshold 的细胞 → 也设为 -1
    → 模拟坏死从中心向外扩散
```

### CUDA 并行化设计

```
blocks = 1024, threads = 64 → 65536 并行线程

每个线程处理多个 voxel (stride loop):
    for (pid = tid; pid < H*W*D; pid += num_threads):

邻域选择 (3×3×3 = 27方向):
    shift ∈ [-1, 0, 1]³ 均匀随机
    → curand_uniform × 27 → 索引 → y_shift, x_shift, z_shift

原子操作:
    atomicAdd → 多线程同时写同一 voxel 时保证数据一致
```

---

## 二、Quantify —— 密度量化算法

### 文件位置

`utils.py` → `Quantify()`

### 输入输出

```
输入: CT 裁剪区域 (只包含器官区域)
      organ_hu_lowerbound = 100
      organ_standard_val  = 0
      outrange_standard_val = 160

输出: processed_organ_region (state初始化用)
      density_organ_map (CA生长概率用)
```

### 算法步骤

```
Step 1: HU → 3 级密度量化
    interval = (160 - 100) / 3 = 20

    HU < 120     → 100 (低密度)   → growth prob = 100%
    120 ≤ HU < 140 → 120 (中密度) → growth prob = 30%
    140 ≤ HU < 160 → 140 (高密度) → growth prob = 10%
    HU ≥ 160     → 160 (不可生长) → growth prob = 0%

Step 2: 生成 density_organ_map (CA生长用)
    copy of 量化后的数组

Step 3: 生成 processed_organ_region (state初始化用)
    量化值 < 160 → 0 (可生长)
    量化值 = 160 → 保留 (不可生长标记)

Step 4: 连通域滤波 (去除小散点)
    k = 20000 voxels
    只保留面积 > 20000 的连通域
    → 过滤掉血管增强中的小分支、噪声点

Step 5: 密度图修正
    被过滤掉的区域 (原标记为160但连通域不够大的):
    density_organ_map 从 160 降为 140 (高密度，非不可生长)
```

### 数学本质

这是一个 **3 级阶梯函数** 的离散化：

```
density(x) = 
    100, if HU(x) ∈ [100, 120)
    120, if HU(x) ∈ [120, 140)
    140, if HU(x) ∈ [140, 160)
    160, if HU(x) ≥ 160 且连通域 > 20000
```

---

## 三、CUDA Kernel 中的 check_tissue —— 组织密度概率

### 文件位置

`cellular.cu:27-50` → `check_tissue()`

### 逻辑

```
__device__ int check_tissue(target_val, organ_hu_lowerbound, interval, density_probability):
    if target_val == 100:  return density_probability <= 1.0    → 100% 可生长
    if target_val == 120:  return density_probability < 0.3     → 30%  可生长
    if target_val == 140:  return density_probability < 0.1     → 10%  可生长
    else:                  return 0                             → 0%   不可生长
```

其中 `density_probability = curand_uniform()`，每次调用生成 [0,1) 随机数。

### 生物学含义

```
低密度区 (HU 100-120, 脂肪浸润):  几乎无阻力 → 100% 可穿透
中密度区 (HU 120-140, 正常实质): 有些阻力 → 30% 概率
高密度区 (HU 140-160, 纤维化):   很大阻力 → 10% 概率
血管壁/边界 (160):                不可穿透 → 0% 概率
```

---

## 四、mass_effect —— 血管/边界侵入

### 文件位置

`cellular.cu:53-67` → `mass_effect()`

### 逻辑

```
mass_effect(curr_val, target_val, ...):
    if curr_val < threshold:    → return 1 (无法侵入)
    else:                       → return 0 (可以侵入)
```

当 `mass_effect == 0` 时（即当前细胞 state ≥ threshold，已经"成熟"）：

```
if target > 162:
    → 直接摧毁边界 (target = 0, density = 100)
    → 模拟肿瘤突破纤维包膜
elif target >= 160:
    → 向边界施加压力 (target += 1)
    → 模拟肿瘤推挤血管壁
```

### 生物学含义

肿瘤细胞需要积累到一定数量（state ≥ threshold）才有足够"力量"去推挤或破坏血管壁/包膜。这是**接触抑制 + 压力累积**的简化模型。

---

## 五、CT 值映射 —— map_to_CT_value

### 文件位置

`generate_tumors.py:171-225` → `map_to_CT_value()`

### 核心公式

```
map_img = img × -(tumor / (threshold + bias × threshold) - 1)
          - (1 - tumor / threshold) × tumor_value
```

其中：
```
tumor       = CA state (0 ~ threshold，高斯模糊后)
threshold   = 10
bias        = np.random.uniform(1, 4)   → 每个 z 切片不同
tumor_value = np.random.randint(5, 15)  → 每个 voxel 不同，高斯模糊
```

### 公式解读

```
当 tumor=0 (无肿瘤):
    map_img = img × -(0 - 1) - (1 - 0) × 0 = img    → 不变

当 tumor=threshold (肿瘤中心):
    map_img = img × -(T/(T+bias×T) - 1)
            = img × -(1/(1+bias) - 1)
            = img × (1 - 1/(1+bias))
            = img × bias/(1+bias)
            当 bias=2: map_img = img × 0.67
            当 bias=3: map_img = img × 0.75
            → 肿瘤中心 HU 降到原值的 55~80%
```

### 处理血管冲突

```
vessel_condition = (density == 160) & (tumor >= threshold/2)
img[vessel] *= (100 + 10) / 160 = 0.69
→ 血管区域的 HU 也降低 31%，模拟肿瘤浸润血管壁后的密度改变
```

---

## 六、种子初始化策略

### 文件位置

`utils.py` → `generate_tumor()` (新版) / `generate_tumors.py` → `main()` (旧版)

### 逻辑

```
for each seed (共 try_max = randint(1, 9) 个):
    1. 60% 概率选在导管区域 (解剖场 field=1)
    2. 40% 概率在器官内随机选
    3. 将种子处 state 设为 threshold/2 = 5
    
    4. 1/3 概率额外初始化 3-10 个邻近点 (±10 vox 偏移)
```

### 种子数量问题

`try_max = np.random.randint(1, 9)` → 1~9 个独立种子。

这在生物学上不符合 PDAC 的单克隆起源，但在原版设计中，多种子是为了保证至少有一个种子能存活和生长（因为随机位置可能落在血管上或包膜外）。

---

## 七、新版 utils.py 的额外功能

### 缺氧凋亡（grow_tumor）

```
每 3 步检测一次:
    local_density = conv3d(tumor_mask, ones(3×3×3))
    if local_density > 16/27 ≈ 60%:
        state = -1 (凋亡)
```

### 坏死阶段（grow_tumor）

```
if death == 0 AND steps > Tumor_size[organ]:
    death_flag = True
    从核心种子点开始设 -1
    CUDA death kernel 扩散 int(steps/7+1) 步
```

### 解剖场（compute_anatomy_field）

```
导管: 器官内 HU 10-60 的区域
血管: 器官内 HU > 180 的区域

导管 → 种子偏置
血管 → density_map 设为 140 (高密度屏障)
```

---

## 八、完整流程时间线

```
          CPU                                          GPU
    ───────────                                    ───────────
    1. 读取 NIfTI (SimpleITK)
    2. 裁剪器官包围盒
    3. Quantify (密度量化)
    4. 生成纹理 (get_predefined_texture)
    5. 计算解剖场 (导管/血管)
    6. 初始化种子
                                       ───→  7. CPU→GPU 拷贝
                                              8. CA 生长循环 × steps:
                                                 8a. update_cellular (growth)
                                                 8b. 每3步: hypoxia 检测
                                                 8c. 坏死阶段: death kernel
                                       ←───  9. GPU→CPU 拷贝
    10. 高斯模糊后处理
    11. map_to_CT_value
    12. 写入 NIfTI
```

---

## 九、技术限制总结

| 限制 | 原因 | 影响 |
|------|------|------|
| 各向同性生长 | 3×3×3 邻域均匀采样 | 只能生成球状肿瘤 |
| 无方向引导 | 靠概率密度阻挡，无主动导向 | 无法模拟血管包绕 |
| 随机多种子 | 为保存活，生物不合理 | 多中心起源矛盾 |
| 缺氧频率高 | 每3步检测60%阈值 | 肿瘤不连通（马赛克） |
| 静态场 | 场不随时间变化 | 无反馈循环 |
