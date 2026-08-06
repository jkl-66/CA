# Interaction-Field CA + Tumor-Host 双向交互 — 阶段 Review

> 面向 GPT 讨论的完整审查报告
> 范围：CUDA kernel + 阻力场 + 胰腺响应场 + 治疗模拟（当前所有代码）
> 状态：**P0/P1 生成相关修复已完成（S1/S2/S3/I9/I1/I5/I10），详见文末"修复记录"**

---

## 一、已实现功能（可信）

| 模块 | 状态 | 位置 |
|------|------|------|
| Interaction-Field CA（softmax 方向选择 + 连续阻力 + 方向压力） | ✅ 编译运行 | `cellular/csrc/interaction.cu` + `interaction_kernel.cu`（同编译进 `Cellular._interaction`） |
| 连续阻力场（HU + 梯度 + 器官位置） | ✅ | `cellular/interaction_ca.py` |
| 导管/血管腔硬约束（excluded bitmask） | ✅ | kernel R2 |
| 方向压力场（26方向累积，原子操作） | ✅ | kernel R2 |
| 拥挤死亡 R3（邻居>18 时以 p_death 死亡） | ✅ | kernel 第二 pass |
| 胰腺响应场 A_τ（萎缩反馈闭环） | ✅ V1 | `host_response.py` |
| 治疗参数干预（4 方案） | ✅ 实验性 | `medical_world_model/` |
| 早期 T1 肿瘤生成（数千 voxels） | ✅ | `run_interaction_v1/v2` |

---

## 二、关键缺陷（按严重度排序）

### 🔴 严重：CUDA kernel 的 3 个正确性问题

**S1. 死细胞可被邻居复活（两路径）**
- 路径 A（确定性，无竞态）：`interaction.cu:90` 跳过目标只判断 `state >= threshold`，`state=-1` 的死格下一轮会被 R2 当空位 `atomicAdd +1` → 复活
- 路径 B（竞态）：R3 用非原子 `state[idx] = -1`（interaction.cu:176），同一步内 R2 的 `atomicAdd` 可能作用在刚标记为 -1 的邻居上
- **影响**：死亡机制不可靠。修复必须同时：R2 排除 `state < 0` 的目标 + R3 用原子写或分离独立 pass；且置 -1 时清零该位置 26 方向压力（联动 S3/P0-3）

**S2. state 超过 threshold 的细胞逃避死亡**
- R3 只检查 `if (curr != threshold) continue`（interaction.cu:156）
- 多个成熟 source 可对同一邻居 `atomicAdd`（且 interaction.cu:90 对 `state[n_idx]` 是非原子读，多线程同时看到空位才并发侵入），使 state 变成 11、12、13…
- 这些细胞 state≠threshold → 永远不参与 R3 → 永不死亡
- kernel 没有 `.clamp()`（原版有 `clamp(max=outrange+2)`）
- **影响**：超阈值细胞堆积，肿瘤内部"僵尸区"不死亡

**S3. 压力场与细胞身份脱节**
- `pressure[idx*26+chosen]` 按 source 细胞 idx 存压力（重置已用 `atomicExch`，interaction.cu:146）
- 但 source 细胞自己会被 neighbor 加 state、被 R3 杀死
- 细胞死亡后其压力残留，**新占据该位置的细胞继承残留压力** → 方向记忆被历史污染（不是"从 0 开始"）
- **影响**：压力场语义模糊，方向记忆不可靠

### 🟠 重要：阻力场与目标不一致

**I1. 胰腺外阻力 R_out=0.5（中等偏高）**
- `build_resistance_field`: `r_tissue[~pancreas_mask] = R_out`（默认 **0.5**，interaction_ca.py:36）
- 之前 v3 版本胰腺外是低密度（易生长，包膜突破后快速扩散）
- 现在 0.5 相对高，**可能抑制了包膜突破后的脂肪浸润扩散**
- 与"突破后进入胰周脂肪快速生长"的临床预期冲突

**I2. 梯度放大的边界效应**
- `r_tissue *= (1 + 0.5 * grad_norm)`，sobel 在器官边界最强
- 胰腺/脂肪界面阻力被放大到 ~1.5（最高）
- 边界阻力高于内部——是否想要的效果？需要实验确认

### 🟠 重要：胰腺响应场 A_τ 与"可校准表型"目标差距

**I3. 萎缩的 CT 影像表现未实现**
- 计划文档：萎缩区域 CT 值应向脂肪偏移（`CT_atrophy = CT + (1-A)·(CT_fat - CT_pancreas)`）
- **代码里没有做**——A 场只有数值，CT 上没有萎缩表现
- 早筛 AI 看的是 CT 不是 A 场 → 生成的"早期PDAC+萎缩"组合在影像上不可见
- **这是"早筛困难样本"定位的关键缺口**

**I4. 表型参数硬编码，不可校准**
- `decay_rate=0.02, contact_threshold=30, duct_influence_radius=5` 写死在 `HostResponseField.__init__` 默认值
- 用户目标："局灶性实质萎缩作为可校准表型，而不是每个模拟病例的固定规则"
- **需要**：不同表型配置（无萎缩/轻微/明显）+ 多 case 展示对比

**I5. contact_duration 单位混乱**
- `compute_H` 每 5 步调用一次，`contact_duration += 1` 每次加 1
- 所以"接触持续步数"实际单位是"更新次数"（1次=5 CA 步）
- threshold=30 → 实际 150 CA 步。文档与代码单位不一致

### 🟡 一般：验证与鲁棒性

**I6. 只跑了 1 病例 × 1 种子（seed=42）**
- 萎缩区域 268 voxels / 42K 肿瘤，是否鲁棒？方差多大？
- 需要多病例（MSD Task07 已有 281 例）+ 多种子

**I7. 可视化只显示单一 z 切片**
- 3D 萎缩分布看不到，A min=0.558 的位置未知
- 应加 3D 统计（萎缩区域体积、与肿瘤的空间关系）

**I8. 治疗模拟与双向交互未整合**
- `medical_world_model/simulate_treatment.py` 用的是单向下游代码（旧版）
- 双向 A_τ 反馈没有进治疗模拟
- 治疗参数（λ_inv, p_death）无文献/数据标定，是拍脑袋的

**I11. 放疗步数覆盖导致疗效高估**
- `treatment_protocols.py:57`：放疗 `n_steps:80` 覆盖了 `run_comparison.py` 统一传入的 `steps=200`
- 放疗只跑 80 步 vs 对照 200 步 → `vol_reduction` 系统性高估放疗疗效
- **修复**：把"辐射损伤"建模为机制（如局部 state 归零/死亡区），而非缩短模拟步数

**I12. 对比图标题残留常量**
- `run_comparison.py:82`：标题 `{-29*100:.0f}%` 恒等于 **-2900%**，图题显示"致死:-2900%"
- **修复**：改为 `res['dead_fraction']*100`

**I13. compute_H 的 pressure 参数是死参数**
- `host_response.py:68` + `run_interaction_v2.py:109`：`compute_H` 的 `pressure` 形参在函数体内从未使用
- 却每 5 步全量 GPU→CPU 拷贝一次（浪费）
- "肿瘤方向压力→宿主反应"通道**实际未实现**，但接口暗示存在
- **修复**：要么实现压力→H_pressure 分量（`H_pressure = clamp(mean(P_τ)/P_max, 0, 1)`），要么删掉该参数

**I14. 化疗/放疗的 p_death 机制错位**
- `treatment_protocols.py:39/:58`：化疗/放疗设 `p_death=0.25/0.5`，但 p_death 只作用于 R3 拥挤死亡（需 19/26 邻居占满）
- 早期分散肿瘤中该机制完全不生效 → "systemic cytotoxic" 与机制不符
- **修复**：为治疗增加独立的全局/局部杀伤机制，或降低 R3 拥挤阈值

**I9. CUDA seed 与 Python seed 脱钩**
- `interaction_kernel.cu:31`：`seed = rand()*100000 + step` 用 C 库 `rand()` 且**无 `srand()`**
- 多个"不同 seed"的运行实际上共享同一个 C rand 序列 → 种子不产生真正的随机差异
- **影响**：文档 I6 建议的"多种子验证"在当前代码下会得到几乎相同的随机序列，无法评估方差

**I10. contact_duration 只增不减**
- `host_response.py:92-95`：肿瘤移开后 `contact_duration` 保持原值（只 reset 肿瘤内部，不 reset 曾接触区域）
- H_dur 一旦达到峰值就永久保持 → 肿瘤绕开该区域后萎缩仍继续累积
- **影响**：与 I4"可校准表型分档"冲突，历史接触区域无法恢复

---

## 三、理论一致性检查

### 与论文定位（Tumor-Host Interaction-Field CA）对照

| 论文声明 | 实现状态 | 差距 |
|---------|---------|------|
| 环境影响肿瘤（单向） | ✅ 阻力场 + 压力场 | — |
| 肿瘤改变环境（双向） | ⚠️ A_τ 数值已实现 | CT 影像未体现 |
| 交互累积触发响应（非体积触发） | ✅ H_duct/H_prox/H_dur | 单位混乱（I5） |
| 响应场反馈到阻力 | ✅ apply_to_resistance | 只降阻力，无纤维化分量 |
| 可校准表型 | ❌ | 参数硬编码（I4） |
| 局灶性萎缩（focal, 非全胰腺） | ✅ 268 vox（0.34%） | 与"局灶"一致 |

### 与 Pixel2Cancer 的差距确认

Pixel2Cancer 论文明确承认**未建模肿瘤引起的器官伴随改变**（点名 focal pancreatic parenchymal atrophy），提出未来加 organ-specific rules。我们的 A_τ 场正是补这个空——这是**有据可查的差异化定位**（PMC8471718 支持局灶性萎缩作为早期征象）。

---

## 四、建议的修复优先级

### P0（正确性，必改）
1. **S1**: R2 排除 `state < 0` 的目标 + R3 用 `atomicExch` 或分离死亡 pass 到独立 kernel（两条路径都要堵）
2. **S2**: kernel 加 `state = min(state, threshold)` 钳位，或 R3 改为 `>= threshold`；同时修 interaction.cu:90 非原子读
3. **S3**: 明确压力场的生命周期语义——R3 置 -1 时清零该位置 26 方向压力（pressure 本就按位置存，见 interaction.cu:103/146；不清理正是新细胞继承残留压力的根源）
4. **I9**: CUDA seed 改为从 Python 直通 `curand_init`（`interaction.cu:48` 已透传 seed 参数，只需 `interaction_kernel.cu:31` 用传入值替换 `rand()`；`torch.manual_seed` 不控制 C 库 `rand()`）——否则多种子验证无法进行

### P1（定位强化）
5. **I3**: 实现 A_τ → CT 映射（萎缩区域密度向脂肪偏移）——这是"早筛困难样本"的影像基础
6. **I4**: 表型参数暴露为可配置（无/轻/重萎缩三档；参数从调用方 `run_interaction_v2.py:85-86` 抽离）
7. **I1**: 确认胰腺外阻力设定（低阻力以支持包膜突破后扩散）
8. **I10**: contact_duration 增加衰减/重置（肿瘤脱离后恢复），否则萎缩无法分档
9. **I5**: contact_duration 单位统一（当前是"更新次数"=5 CA 步，文档与代码口径对齐），并入 I4/I10 一并处理

### P2（验证，依赖 P0 修复 I9 后完成）
10. **I6**: 多病例多种子跑（修好 I9 后才有意义），报告方差
11. **I7**: 3D 萎缩统计 + 可视化
12. **I8**: 治疗模拟接入双向反馈
13. **I2**: 明确梯度放大只作用于胰腺内侧（外侧被 R_out 覆盖为常数），确认边界阻力预期
14. **I11**: 放疗改为机制建模（局部杀伤/state 归零），删除 `n_steps:80` 覆盖
15. **I12**: 修 `run_comparison.py:82` 图题残留常量 -2900%
16. **I13**: 实现压力→H_pressure 通道或删除 compute_H 的 pressure 死参数
17. **I14**: 为化疗/放疗增加独立杀伤机制（不依赖 R3 拥挤死亡），或降低 R3 阈值

---

## 五、当前结论

**概念上**：Tumor-Host 双向交互是正确且差异化的定位——Pixel2Cancer 明确没有做，且有文献支持（局灶性萎缩是早期 PDAC 征象）。

**实现上**：V1 跑通了闭环（肿瘤→接触→A 衰减→阻力降→肿瘤+4%），但存在 3 个 CUDA 正确性 bug（S1-S3）和 1 个定位缺口（I3 萎缩无 CT 表现）。

**建议**：先修 S1-S3（正确性），再实现 I3（萎缩 CT 映射）——前者让模型可靠，后者让结果可被筛查 AI 使用。

---

## 修复记录（2025-07-31）

### 已修复（P0 正确性 + P1 生成相关）
| 项 | 修复内容 | 验证 |
|----|---------|------|
| **S1** | R2 目标排除 `state<0`（路径 A）；侵入用 atomicCAS 条件加（路径 B）；R3 死亡用 atomicExch | state range=[-1,10]，dead=19K 稳定 |
| **S2** | R3 条件改 `>=threshold`（超阈值参与死亡）；R1 增殖改 CAS 严格钳位 | overfull=0，max=10 |
| **S3** | R3 置 -1 时清零该位置 26 方向压力 | 代码级验证 |
| **I9** | seed 从 Python 直通 `curand_init`（去掉 C `rand()`） | 不同 seed 产生不同轨迹 |
| **I1** | 胰腺外阻力 R_out 0.5→0.3 | 包膜突破后扩散增强（44.5K vox） |
| **I5** | contact_duration 单位统一为 CA 步（+update_every） | 萎缩更深（A min=0.472） |
| **I10** | 非接触区 contact_duration 衰减恢复 | 肿瘤脱离后恢复 |
| **review should-fix** | kernel 启动加 `cudaGetLastError` + `TORCH_CHECK` | 错误可被捕获 |

### 已知限制（非 bug）
- **同 seed 不可复现**：并发 kernel 的 in-place 异步更新对线程调度敏感，与原版 Pixel2Cancer 非确定性一致；多种子验证用"不同 seed 不同轨迹"即可

### 待修复（治疗模拟相关，暂缓）
I8, I11, I12, I13, I14（治疗模拟后续处理）
