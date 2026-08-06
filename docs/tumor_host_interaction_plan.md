# Tumor-Host Interaction-Field CA：详细分析与实现方案

## 一、核心理念升级

### 当前状态（单向）

```
组织阻力场 R  ←  胰腺结构 (导管/血管/边界)
      ↓
CA 肿瘤生长 N_τ  ←  种子初始化
```

肿瘤生长受环境影响，但环境不因肿瘤改变。

### 目标状态（双向交互）

```
          ┌─────────────────────────────────────┐
          │         第 τ 步                       │
          │                                     │
          │  CA 肿瘤生长: N_τ = CA(N_{τ-1}, R_{τ-1}, P_{τ-1})  │
          │                                     │
          │  交互累积: I_τ = f(N_τ, 导管接触,     │
          │                   血管接触, 局部压力)    │
          │                                     │
          │  胰腺响应: A_τ = A_{τ-1} - η_A · I_τ  │
          │                                     │
          │  阻力更新: R_τ = R_0 + g(A_τ)        │
          │                                     │
          └──────────┬──────────────────────────┘
                     │ 进入 τ+1 步
                     ▼
```

### 生物学对应

| 响应 | 生物学过程 | 影像表现 | CA 建模 |
|------|-----------|---------|---------|
| **局灶性实质萎缩** | 肿瘤压迫胰管 → 上游腺体萎缩 | 局部胰腺变薄、CT值变化 | A_τ 下降 → R_τ 改变 |
| **胰管扩张** | 肿瘤堵塞主胰管 → 上游扩张 | 胰管直径 > 3.5mm | 记录阻塞状态 |
| **纤维化** | 肿瘤诱导促纤维增生反应 | 局部密度增高 | A_τ 纤维化分量 → R_τ 升高 |
| **脂肪替代** | 萎缩腺体被脂肪取代 | CT 值接近脂肪 | A_τ 脂肪化分量 → CT映射改变 |

---

## 二、新增组件设计

### 2.1 胰腺响应场 A_τ(x) ∈ [0, 1]

**物理意义**：x 处胰腺实质的"健康程度"。
- A = 1.0：原始正常实质
- A = 0.0：完全萎缩/消失

**初始化**：A_0(x) = 1.0 for all x in pancreas

**更新规则**（每步）：

```
A_{τ+1}(x) = A_τ(x) - decay_A · H_τ(x)
```

其中 H_τ(x) ∈ [0, 1] 是累积的宿主影响场。

### 2.2 宿主影响场 H_τ(x)

H_τ 由四个分量构成, 每个分量都可独立开关和校准：

```
H_τ = w_duct · H_duct + w_pressure · H_pressure + w_proximity · H_proximity + w_duration · H_duration
```

#### 分量 1：H_duct — 导管交互影响

当肿瘤细胞接触或围绕导管时，影响导管上游区域：

```
H_duct(x) = 
    1  if x 在肿瘤接触的导管段上游 5mm 内
    0  otherwise
```

**生物学依据**：PDAC 堵塞胰管 → 上游腺体分泌受阻 → 实质萎缩。这是局灶性萎缩最主要的机制。

#### 分量 2：H_pressure — 局部压力影响

基于方向压力场 P_τ 的局部累积：

```
H_pressure(x) = clamp(mean(P_τ[N_26(x)]) / P_max, 0, 1)
```

其中 N_26(x) 是 x 的 26 邻域，P_max 是归一化常数。

**生物学依据**：肿瘤膨胀对周围组织产生机械压力 → 局部缺血 → 实质减少。

#### 分量 3：H_proximity — 肿瘤邻近影响

```
H_proximity(x) = exp(-d_T(x)² / (2σ_p²)) if d_T(x) < 5mm
```

d_T(x) 是 x 到最近肿瘤细胞的距离。

**生物学依据**：肿瘤分泌的细胞因子（TGF-β, SHH）影响周围基质 → 间质反应。

#### 分量 4：H_duration — 接触持续时间影响

```
H_duration(x) = min(contact_steps(x) / threshold_steps, 1)
```

记录肿瘤与胰腺组织接触的持续步数。短暂接触不产生显著影响，持续接触才会触发响应。

**生物学依据**：急性压迫不会立即导致萎缩，慢性持续压迫才产生结构性改变。

### 2.3 阻力场更新

```
R_{τ+1}(x) = R_0(x) + λ_atrophy · (1 - A_τ(x)) · ΔR_atrophy
             + λ_fibrosis · fibrosis_flag · ΔR_fibrosis
```

- 萎缩区域：阻力下降（萎缩组织更容易被肿瘤取代）
- 纤维化区域：阻力上升（促纤维增生反应使组织变硬）
- 两个过程可以共存，但取主导效应

### 2.4 CT 映射改变

当 A_τ < 阈值时，CT 值应反映萎缩表现：

```
CT_atrophy(x) = CT_original(x) + (1 - A_τ(x)) · (CT_fat - CT_pancreas)
```

即萎缩区域从胰腺 CT 值向脂肪 CT 值偏移。

---

## 三、CUDA 内核修改

### 新增 Tensor

```cuda
float* host_response      // (D,H,W)  A_τ, 初始 1.0
int* interaction_duration  // (D,H,W)  接触持续步数计数器
int* duct_contact_upstream // (D,H,W)  导管上游标记
```

### 每步新增计算

```
Step 1: 更新接触持续步数
    for each tumor cell:
        for each neighbor:
            if neighbor is pancreas tissue:
                interaction_duration[neighbor] += 1

Step 2: 检测导管接触 (已有 excluded 标记)
    for each tumor cell:
        if 26邻域中有 excluded(duct) 的细胞:
            duct_contact_upstream[上游方向] = 1

Step 3: 更新 H_τ(x)
    合并四个分量 -> 每个胰腺体素得到 H 值

Step 4: 更新 A_τ(x)
    A -= decay_rate * H
    
Step 5: 更新 R_τ(x)
    R 根据 A 的变化调整
```

**执行频率**：H_τ 和 A_τ 的更新不需要每步都做。每 5-10 步更新一次即可，节省计算量。

---

## 四、Python 侧实现

```python
class HostResponseField:
    """胰腺响应场管理"""
    
    def __init__(self, shape, duct_mask, pancreas_mask):
        self.A = np.ones(shape, dtype=np.float32)  # 响应场
        self.H = np.zeros(shape, dtype=np.float32)  # 影响场
        self.contact_duration = np.zeros(shape, dtype=np.int32)
        self.duct_upstream = np.zeros(shape, dtype=np.uint8)
        self.duct_mask = duct_mask
        self.pancreas_mask = pancreas_mask
        
    def compute_H(self, state, pressure, excluded, step):
        """计算当前步的宿主影响场"""
        tumor = (state >= 10) & (state < 160)
        
        # H1: 导管交互
        duct_contact = self._detect_duct_contact(tumor, excluded)
        
        # H2: 局部压力
        local_pressure = self._compute_local_pressure(pressure, tumor)
        
        # H3: 邻近影响
        prox = self._compute_proximity(tumor)
        
        # H4: 持续接触
        self.contact_duration[tumor] = 0  # 肿瘤内部归零
        # 肿瘤邻域的胰腺体素增加计数
        from scipy.ndimage import binary_dilation
        tum_dilated = binary_dilation(tumor, iterations=2)
        new_contact = tum_dilated & self.pancreas_mask & ~tumor
        self.contact_duration[new_contact] += 1
        
        duration_norm = np.clip(self.contact_duration / 50.0, 0, 1)
        
        self.H = (0.4 * duct_contact + 
                  0.2 * local_pressure + 
                  0.2 * prox + 
                  0.2 * duration_norm)
    
    def update_A(self, decay_rate=0.01):
        """更新响应场"""
        self.A = np.clip(self.A - decay_rate * self.H, 0, 1)
    
    def update_resistance(self, R):
        """根据 A 更新阻力场"""
        # 萎缩区域阻力下降
        atrophied = (self.A < 0.8) & self.pancreas_mask
        R[atrophied] = R[atrophied] * (0.5 + 0.5 * self.A[atrophied])
        return R
```

---

## 五、第一版最小实现（建议）

### 5.1 不需要做的

- ❌ 纤维化和脂肪替代的 CT 映射修改（V2 再做）
- ❌ 胰管扩张的几何模拟（V2 再做）
- ❌ 完整的 CUDA kernel 重写

### 5.2 需要做的（V1）

| 组件 | 实现位置 | 复杂度 |
|------|---------|--------|
| A_τ 场初始化 | CPU, Python | 1 行 |
| H_τ 计算（简化版，仅 H_duct + H_proximity） | CPU, Python, 每 5 步一次 | ~20 行 |
| A_τ 更新 | CPU, Python | 1 行 |
| R_τ 反馈 | 更新 GPU tensor, 一步 sync | ~5 行 |
| 可视化对比（有/无响应场） | Python, matplotlib | ~30 行 |

---

## 六、与 Pixel2Cancer 的差距

| 维度 | Pixel2Cancer | 我们的 V1 | 目标 V2 |
|------|-------------|-----------|---------|
| 环境→肿瘤 | ✅ 阻力场 | ✅ 连续阻力场 + 方向压力 | ✅ |
| 肿瘤→环境 | ❌ 明确未建模 | ✅ 胰腺响应场 A_τ | ✅ |
| 局灶性萎缩 | ❌ 在讨论中提出需要加 | ⚠️ 简化版 | ✅ 完整版 |
| 导管交互 | ❌ 仅阻挡 | ✅ 接触检测 + 上游影响 | ✅ |
| 治疗后变化 | ❌ | ✅ 基本治疗参数调整 | ✅ |
| 双向闭环 | ❌ | ⚠️ 简化 A→R→CA | ✅ |

---

## 七、验证方式

1. **A_τ 分布可视化**：展示萎缩区域与肿瘤位置的空间关系
2. **有/无响应场的肿瘤形态对比**：响应场是否改变了肿瘤形状
3. **局灶性萎缩区域定量**：萎缩区域大小/位置与肿瘤 T 分期的相关性
4. **早筛模拟**：生成的"早期肿瘤+萎缩"组合是否与文献描述的早期 PDAC 征象一致
