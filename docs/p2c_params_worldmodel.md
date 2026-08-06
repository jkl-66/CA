# P2C 参数来源 + 世界模型路径 —— 决策文档

## 1. Pixel2Cancer 参数是手工调还是学习？—— 100% 手工调

从源码逐行确认（`utils.py`, `cellular.py`）：

| 参数 | 来源 | 证据 |
|------|------|------|
| `Tumor_size` | **手工硬编码** | `Tumor_size = {'liver': 50, 'pancreas': 30, 'kidney': 30}` |
| `kernel_size` | 手工传值 | `grow_tumor(..., (3,3,3), ...)` |
| `threshold` | 手工传值 | 调用处 `threshold=10` |
| `organ_hu_lowerbound/standard/outrange` | 手工传值 | `100, 0, 160` |
| `grow_per_cell/max_try` | 默认参数 | `update_cellular(..., grow_per_cell=1, max_try=-1)` |
| `map_to_CT_value` 的 ΔHU | 手工 uniform | `difference_1 = np.random.uniform(65, 145)` |

**结论**：Pixel2Cancer **没有任何学习**——全部参数是经验/手工设定。这是其设计选择（CA 可解释性），也是我们的机会：**我们至少应有一处"从数据学习"**（如 MSD 真实数据学习萎缩-肿瘤空间先验、或表型分布），否则与 P2C 相比无方法学增量。

## 2. 我们的参数现状

| 参数 | 来源 | 状态 |
|------|------|------|
| 阻力场 (a,b,c) | 手工 | 声明为 simulation params（非校准常数） |
| CA score 权重 (λ) | 手工 | 同上 |
| 萎缩 ΔHU | **病例内统计** | 已从硬编码改为 fat_median - pan_median |
| 胰管液体 HU | **病例内统计** | 基线 - 40 |
| 表型概率 E0-E4 | 手工 (15/25/25/30/5) | 需文献/数据校准 |

## 3. 怎么做到世界模型（可执行路径）

### 现状
`world_model/` 已有：train_vae.py（VAE）、train_dynamics.py（隐空间动力学）、
local_diffusion.py（局部纹理）、condition_fields.py（F_T/F_M/F_B/U 规则构造）。

### 关键问题
当前 U 场是**规则构造**（肿瘤中心向外辐射），不是从真实纵向病例学习；
VAE/dynamics 未接入 CA 生成的多时间点序列。

### 推荐路径（三步，可辩护）

```
Step 1: 用 region 版 CA 生成多时间点状态序列
        M_t0 → M_t1 → ... → M_tN（不同 steps，同一 seed 的演化）
        + 每帧的区域响应 CT（萎缩/胰管随肿瘤进展演变）
        → 形成"伪纵向"训练集（解决真实纵向数据稀缺）

Step 2: 隐空间学习
        VAE: 编码 (CT, M_t) → z_t
        Dynamics: 学习 z_{t+Δt} = f(z_t, Δt, conditions)
        conditions = 解剖场/阻力场/A场（我们的"场"成为隐空间条件）

Step 3: 干预（治疗）条件
        在动力学中注入 treatment 条件（如化疗 → c_inv 下降）
        → 生成治疗后演化（Medical World Model 式）

关键点：CA 的"场"（阻力/边界/宿主响应）作为**可解释的隐空间条件注入**，
而不是黑盒。这是我们区别于纯 VAE/diffusion 世界模型的可辩护点。
```

### 诚实定位
- 当前：CA 是**确定性先验生成器**（规则 + 病例统计）
- 未来：CA 提供**物理一致的伪纵向轨迹** → 训练隐空间动力学 → 世界模型
- CA 的场是可解释条件，diffusion 提供纹理级 realism

## 4. 下一步执行

1. ✅ 多病例验证（gen_multicase.py，MSD 12 例）——进行中
2. 表型概率用 MSD 真实数据校准（萎缩出现率 vs Gonda 26.6%）
3. 世界模型：CA 多时间点 → VAE → dynamics（world_model/ 已有骨架）
4. 上传 GitHub（用户 HPC 检测需要）
