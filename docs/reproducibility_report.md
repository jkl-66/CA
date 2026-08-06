# Interaction-Field CA — 复现性与底层架构报告

> 面向 GPT 审查的完整技术报告
> 日期：2025-08-01
> 目的：解释生成流程、坏死来源、参数设计与场设计，使另一位 GPT 可根据命令、参数和文件路径复核。

---

## 0. 报告摘要（30 秒版）

- 在健康胰腺 CT 上用 **CUDA 细胞自动机** 生成 PDAC 肿瘤，含**连续阻力场 + 方向压力场 + 胰腺响应场（双向）**。
- 坏死过多（~30%）的根因是 **R3 crowding-death 参数过激**（`occupied>18` + `p_death=0.1`），单一机制，非多机制叠加。
- 修复：R3 参数化（`occupied_threshold=24` + `p_death=0.01`），坏死比从 **30.4% → 5.9%**（5 seed 平均，含血管 mask 修复），state 严格限制 `[-1, 10]`。
- **已由代码验证** 与 **模型假设** 在本文档中明确区分。

---

## 1. 研究目的与非目标

### 目标
- 复现从健康 CT → 肿瘤 mask + 合成 CT 的完整生成流程；
- 量化解释坏死来源（本报告核心）；
- 提供可复核的参数、命令、输出文件。

### 非目标（明确不声明）
- ❌ 不声称已完成临床校准或医学真实性验证；
- ❌ 不声称生成结果与真实 PDAC 病理一一对应；
- ❌ 不声称"严格位级可复现"（见 §8 随机性限制）。

---

## 2. 软件与硬件环境

| 项 | 值 |
|----|-----|
| OS | Windows / amd64 |
| Python | 3.11 (conda env `jkl`) |
| PyTorch | 2.8.0.dev20250416+cu128 |
| CUDA | 12.8 (nvcc 12.8.93) |
| MSVC | VS 2022 BuildTools 19.50 (需 `-allow-unsupported-compiler`) |
| GPU | NVIDIA RTX 5070 Ti (12GB) |
| 关键包 | numpy, scipy, SimpleITK, nibabel, cv2, scikit-learn, matplotlib |

CUDA extension 编译方式：
```bash
export PATH="/c/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Tools/MSVC/14.50.35717/bin/Hostx64/x64:$PATH"
cd Tumor_Synthesis/cellular
python setup.py build_ext --inplace   # 产出 Cellular._interaction (interaction CA)
# 运行前需把 CUDA DLL 路径加入 PATH（见 run_interaction_v2.py 头部）
```

---

## 3. 数据与预处理

| 项 | 值 |
|----|-----|
| 数据来源 | TCIA Pancreas-CT `PANCREAS_0001` |
| CT 文件 | `G:/JHU_CA/nifti/PANCREAS_0001.nii.gz` |
| Label 文件 | `G:/JHU_CA/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz` |
| 体素间距 | 0.859 × 0.859 × 1.0 mm |
| 裁剪范围 | 胰腺包围盒 ±5 vox（z≈[99,169], y≈[219,288], x≈[192,353] → crop 81×80×172） |
| 胰腺 mask | label > 0.5 |
| 导管 mask | `compute_anatomy_field`: 胰腺内 HU ∈ (10, 60) |
| 血管 mask | `compute_anatomy_field`: 胰腺内 HU > 180（修复前为 (180,160) 恒空，已修） |
| 背景 | 胰腺外（含胰周脂肪） |

**注意**：导管/血管由 HU 阈值分割，非解剖分割——这是**模型假设**（文档记为"粗粒度先验"）。

---

## 4. 底层架构（4 层）

```
┌──────────────────────────────────────────────┐
│ L1 Python 调度层                              │
│   run_interaction_v2.py → run_bidirectional() │
│   种子采样 + 场构建 + 每步循环 + 输出导出        │
├──────────────────────────────────────────────┤
│ L2 CUDA CA 层                                 │
│   Cellular._interaction.update_interaction()  │
│   R1 增殖 (CAS) / R2 场驱动侵入 / R3 拥挤死亡   │
├──────────────────────────────────────────────┤
│ L3 场（Python 预计算 + 每5步更新）              │
│   resistance(连续) / pressure(26方向) /         │
│   excluded(bitmask) / A 响应场 → H → R 闭环     │
├──────────────────────────────────────────────┤
│ L4 CT 导出层                                  │
│   export_3d.py → NIfTI mask/ct/state/A + PNG   │
└──────────────────────────────────────────────┘
```

### L1 调度层
- `run_bidirectional()`：构建场 → 分配 CUDA tensors → 种子 → 循环 `steps+1` 次 `update_interaction` → 每 `update_every=5` 步更新 A 场并回写 resistance。

### L2 CUDA CA 层（`interaction.cu`）
每步两遍 kernel：
- **Pass 1**：对每个非空非死非边界细胞：
  - R1 增殖：`state<threshold` 用 atomicCAS 条件 +1（严格钳位 ≤threshold）；
  - R2 侵入：对 26 邻居计算 score = `-R + λ_press·P + λ_inv·c_inv + noise`，softmax 采样方向，sigmoid 判成功，成功用 atomicCAS 加邻居、失败该方向压力 +1（胰腺外方向不累积压力）；
- **Pass 2**（R3）：对 `state∈[threshold, outrange)` 细胞，统计 26 邻居中 `state≥threshold` 数 `occupied`，若 `occupied > occupied_threshold` 且随机 < p_death → 置 -1 并清零该位置 26 方向压力。

### L3 场
- **resistance**：连续阻力，HU+梯度+区域差异化（见 §6）。
- **pressure**：`(D,H,W,26)` 每方向累积侵入失败次数，成功重置。
- **excluded bitmask**：bit0=导管腔、bit1=血管腔（硬约束，不可侵入）、bit2=胰腺外（非硬约束，但压力不累积——突破是侵袭性事件）。
- **A 响应场**（`host_response.py`）：`H = 0.4·H_duct + 0.3·H_prox + 0.3·H_dur` → `A -= decay_rate·H·pancreas` → `R' = R·(0.6+0.4·A/0.9)`（萎缩区阻力下降）。

### L4 CT 导出层（`export_3d.py`）
- `smooth_tumor_mask`：soft=clip(state/10,0,1)，坏死(state<0)置 1.0（实心），轴向高斯模糊 σ=0.8，>0.5 二值，最大连通域；
- `map_tumor_to_ct`：肿瘤区 CT -= |ΔHU|·w（ΔHU 采样自真实 PDAC 分布 mean=-15.6,std=34.6），坏死区额外 -30 HU；
- 输出 NIfTI：`mask`(1=肿瘤,2=胰腺)、`ct`(合成)、`state`(原始)、`A`(响应场)。

---

## 5. 状态变量与状态转移

| state | 语义 | 来源 |
|-------|------|------|
| `-1` | 坏死（不可复活、不可再占位） | R3 crowding death（唯一路径） |
| `0` | 空位 | 初始 |
| `1..threshold-1` | 增殖态（5-9 为生长前沿） | R1 增殖 |
| `≥threshold(10)` | 成熟肿瘤 | R1/R2 |
| `≥outrange(160)` | 边界标记 | 初始（非胰腺） |
| excluded bitmask | 不可侵入语义（导管/血管腔） | 场构建 |

**验证过的性质**：
- ✅ state 严格 ≤ threshold（R1/R2 均用 atomicCAS 条件加，实测 max=10）；
- ✅ 死细胞不被复活（R2 排除 `state<0` 目标，`interaction.cu:99`）；
- ✅ R3 死亡时清零 26 方向压力（`interaction.cu:204-207`）。

---

## 6. 场的设计

### Φ_tissue 连续阻力场
| 项 | 值 |
|----|-----|
| 构建 | `pdac_anatomy.build_pdac_resistance` |
| 胰腺内基线 | `clip((HU-80)/150, 0.1, 1.0) × (1+0.5·grad_norm)` |
| 胰头(长轴<0.33) | +0.10（致密腺体） |
| 胰尾(长轴≥0.66) | -0.10（脂肪多） |
| 导管壁走廊(≤3vox) | **0.20**（PDAC 沿导管播散低阻力通道） |
| 胰腺外 0-5mm | 1.20 |
| 胰腺外 5-15mm | 1.50 |
| 胰腺外 >15mm | 1.80 |
| 依据 | 解剖学 + PDAC 沿导管播散（**模型假设，非校准值**） |

### Φ_duct / Φ_vessel
- 管腔 = excluded bit0/bit1（硬约束，`R=∞` 语义）；
- 导管壁走廊 = 低阻力（沿导管生长，无需人为方向标注——阻力差自然引导）。

### Φ_capsule（胰腺外突破）
- 胰腺外非硬约束，但 **压力不累积**（bit2）——突破是侵袭性（c_inv）驱动，非压力累积驱动；
- 分层阻力 1.2/1.5/1.8 限制外溢范围（T3 局灶突破而非全腹扩散）。

### Φ_pressure 方向压力场
- `(D,H,W,26)` 每方向累积侵入失败次数；
- score 中 `+λ_press·P`，softmax 选择方向，成功概率 `σ(λ_press·P + λ_inv·c_inv - R)`；
- 胰腺外目标压力恒为 0（不累积不生效）。

### Φ_host 胰腺响应场（双向，仅 bidirectional=True）
| 分量 | 权重 | 触发 |
|------|------|------|
| H_duct | 0.4 | 肿瘤接触导管上游（距导管≤5mm 高斯） |
| H_prox | 0.3 | 肿瘤边缘 5mm 内高斯衰减 |
| H_dur | 0.3 | 持续接触步数/contact_threshold(30)，非接触区衰减 |
| 更新 | A -= 0.02·H·pancreas，每 5 步 | |
| 反馈 | R' = R·(0.6+0.4·A/0.9)，萎缩区阻力下降 | |

---

## 7. 参数表（默认值 + 依据标注）

| 参数 | 默认 | 代码位置 | 作用 | 依据 |
|------|------|---------|------|------|
| `threshold` | 10 | kernel | 成熟阈值 | Pixel2Cancer 继承 |
| `lambda_press` | 0.5 | kernel | 压力对 score 权重 | 启发式 ⚠️ |
| `lambda_inv` | 0.3 | kernel | 侵袭性对 score 权重 | 启发式 ⚠️ |
| `c_inv` | 1.0 | kernel | 基线侵袭性 | 启发式 ⚠️ |
| `T` | 0.5 | kernel | softmax 温度 | 启发式 ⚠️ |
| `p_death` | **0.01**（原0.1） | kernel R3 | 每步死亡概率 | **本次校准**：0.1→30%坏死, 0.01→6% |
| `occupied_threshold` | **24**（原18） | kernel R3 | 死亡需 >N/26 邻居占满 | **本次校准** |
| `R_out` 分层 | 1.2/1.5/1.8 | pdac_anatomy | 胰腺外阻力 | 启发式 ⚠️ |
| 导管走廊 | 0.20 | pdac_anatomy | 沿导管低阻力 | PDAC 沿导管播散（假设）⚠️ |
| `decay_rate` | 0.02 | host_response | A 场衰减 | 启发式 ⚠️ |
| `contact_threshold` | 30 | host_response | 接触持续步数 | 启发式 ⚠️ |
| `duct_influence_radius` | 5 | host_response | 导管上游影响 | 启发式 ⚠️ |
| `head_prob/body_prob` | 0.60/0.25 | pdac_anatomy | 种子位置分布 | **流行病学**（ACS/NCCN/AJCC）✅ |
| `duct_bias` | 0.6 | pdac_anatomy | 种子导管偏置 | PDAC 导管起源（假设）⚠️ |
| ΔHU 映射 | N(-15.6,34.6) | export_3d | 肿瘤低密度 | **真实数据统计**（MSD 30例）✅ |

**✅ = 有数据/文献依据；⚠️ = 启发式/先验，未校准。**

---

## 8. 坏死机制审计（本报告核心）

### 修复前（A 配置：p_death=0.1, thr=18）
- 坏死比：28.4-31.1%（5 seed），平均 **29.7%**（含血管 mask 修复）；
- 机制：R3 每步对 `occupied>18` 的致密内部细胞 10% 死亡，200 步线性累积；
- 无 hypoxia（v2 链路不含 run_fields_v3 的 Φ_hypoxia）——单一机制；
- export 层双重放大：坏死置 soft=1.0（实心）+ 额外 -30HU（视觉黑洞）。

### 修复后（B 配置：p_death=0.01, thr=24）
- 坏死比：5.5-6.2%（5 seed），平均 **5.9%**（含血管 mask 修复）；
- 机制：仅几乎完全包围（>24/26）的细胞以 1% 概率死亡；
- alive 肿瘤 32-46K vox（修复前 23-32K），形态更完整；
- state 严格 [-1, 10]（无超阈值，无复活）。

### 修复参数化方式
- `occupied_threshold` 和 `p_death` 提为 kernel 参数，Python 可逐次校准；
- 单一主死亡机制（R3），无双重叠加。

---

## 9. 随机性与复现限制

| 随机源 | 控制方式 | 可复现性 |
|--------|---------|---------|
| NumPy `default_rng(seed)` | seed | ✅ 种子位置确定 |
| CUDA `curand_init(seed,tid,step)` | seed 直通 kernel | ⚠️ 见下 |
| CUDA 线程调度（in-place 异步更新） | 无 | ❌ **同 seed 不位级可复现** |

**关键限制**：CUDA kernel 采用 in-place 异步更新（线程直接 atomicAdd 到 state），线程调度顺序不定 → 即使相同 seed，两次运行位级不同。这与原版 Pixel2Cancer 的非确定性一致。

**建议**：
- 复现实验用**多 seed 分布 + 置信区间**，不宣称单次位级可复现；
- 如需严格确定性，需改双缓冲同步更新（较大重构，未实施）。

---

## 10. 运行命令

```bash
# 环境
conda activate jkl
export PATH="<MSVC>/bin/Hostx64/x64:$PATH"

# CUDA extension 编译
cd Tumor_Synthesis/cellular && python setup.py build_ext --inplace
cp build/lib.win-amd64-cpython-311/Cellular/_interaction*.pyd Cellular/

# 单病例基线（双向交互）
cd Tumor_Synthesis && python run_interaction_v2.py

# 坏死消融实验矩阵（5 seed × 2 配置）
python experiment_matrix.py
# 输出: output_interaction_v2/experiments/experiments.json

# 5 个 PDAC 生成（3D NIfTI + PNG）
python gen_5_pdac.py
# 输出: output_interaction_v2/pdac_{42,7,123,2024,777}_{mask,ct,state,A}.nii.gz + .png
```

---

## 11. 验收结果（实测）

### 坏死消融（seed=42, steps=200）
| p_death | thr | 坏死比 |
|---------|-----|--------|
| 0.100 | 18 | 30.3% |
| 0.050 | 18 | 27.2% |
| 0.020 | 18 | 21.7% |
| 0.010 | 18 | 16.3% |
| 0.005 | 18 | 10.6% |
| **0.010** | **24** | **5.8%**（修复后默认，seed=42 实测） |

### 实验矩阵（5 seed，含血管 mask 修复后）
| 配置 | 坏死范围 | 平均 | alive 范围 |
|------|---------|------|-----------|
| A（原风格） | 28.4-31.1% | 29.7% | 24-32K |
| B（修复后） | 5.5-6.2% | **5.9%** | 32-45K |

> 血管 mask 修复（utils.py:329 区间 180<160→180<2000，vessel 3061 vox 生效）后坏死数字如上；修复前 B 配置平均 6.3%（无血管屏障）。差异 <1pp，结论不变。

---

## 12. 未完成校准项（诚实清单）

- `lambda_press/lambda_inv/c_inv/T`：启发式，无文献/数据校准；
- 胰腺外分层阻力 1.2/1.5/1.8：启发式；
- 导管走廊 0.20、A 场 decay_rate/contact_threshold：启发式；
- 同 seed 位级不可复现（CUDA 并发）；
- 生成结果未与真实 PDAC 肿瘤做临床对比验证。
