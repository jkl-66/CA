# 场 → mask 完整影响链路

> 理清每个"场"从输入到最终 mask/CT 的完整推理与影响路径。
> 关键区分：**前向场影响 CA 生长 → 决定肿瘤 mask**；**后向场在肿瘤完成后
> 只改 CT 外观，不反向影响 mask**。

---

## 一、总览：两阶段链路

```
┌─────────────── 阶段 A：前向（决定 mask）───────────────┐
│ 输入 CT + 胰腺mask + seed                                │
│   │                                                      │
│   ├─→ 解剖场 Φ_anatomy: 导管/血管检测                    │
│   ├─→ 阻力场 R(x): 从 CT 派生                            │
│   ├─→ 边界场 B_P(x): 胰腺 SDF                            │
│   ├─→ 排除场 E(x): 导管/血管 lumen（硬约束）              │
│   │                                                      │
│   ▼ CA kernel 每步（softmax 选择）                       │
│   score(y) = -w_R·R(y) - w_B·B_P(y) + w_P·P(x→y) + w_I·c_inv│
│   │                                                      │
│   ├─→ 肿瘤 mask M_T（state ≥ threshold）                 │
│   └─→ 压力场 P(x→y) 更新（方向记忆，下一轮影响 score）     │
└──────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────── 阶段 B：后向（只改 CT，不改 mask）────────┐
│ 肿瘤完成 → 区域计算（多通道 mask）                        │
│   ├─→ reason_map（每体素唯一修改原因）                    │
│   ├─→ A 场（上游萎缩外观）：CT 向脂肪 (fat_median-pan_median)│
│   ├─→ 胰管液体化：CT = 导管基线 - 40                      │
│   ├─→ 接触带：CT -= 0.3×MAD                               │
│   └─→ (可选) 几何形变：位移场重采样（默认关闭）            │
└──────────────────────────────────────────────────────────┘
```

**核心规则**：mask 只由阶段 A 决定；阶段 B 只改 CT 强度/外观。

---

## 二、每个场的完整影响链路

### 1. 解剖场 Φ_anatomy（compute_anatomy_field）
- **输入**：CT crop + 胰腺 mask
- **计算**：HU 10-60 低密度管状结构 → duct；HU > 180 高密度 → vessel
- **影响**：
  - → 排除场 E：导管/血管 lumen 设 bit0/bit1（**硬排除，永不入侵**）
  - → 上游方向：PCA 长轴确定"胰头在哪端"（head_at_low_axis）→ 上游方向
  - → A 场 H_duct：肿瘤接触导管区 → 上游萎缩响应
  - → 胰管扩张：上游胰管段检测
- **不直接影响 mask 形状**（只通过排除/响应间接影响）

### 2. 阻力场 R(x)（build_pdac_resistance）★ 决定 mask 的主场
- **输入**：CT + 胰腺 mask
- **计算**（病例内相对归一化）：
  ```
  z_HU(x) = clip((X - median(X_P)) / IQR(X_P), -3, 3)   ← HU 相对胰腺基线
  g(x)    = |∇X| / Q95(|∇X|_P)                          ← 局部梯度/变异性
  R_img   = sigmoid(a·z_HU + b·g + c)                    ← 胰腺内
  R_ext   = r0 + r1·d_outside                            ← 胰腺外距离惩罚
  ```
- **影响链路**：CT 密度越高/边界越规则 → 阻力越高 → **CA 越难占据该体素**
  - 胰腺内：高 HU（血管/钙化区）阻力高 → 肿瘤绕行
  - 胰腺外：距离越远阻力线性上升 → 早期难突破
- **直接决定 mask 形状**（score 中的 -w_R·R 项）

### 3. 边界场 B_P(x)（build_boundary_field）
- **输入**：胰腺 mask
- **计算**：胰腺 SDF 指数衰减（sigma_P=2.0）
- **影响**：胰腺边界附近阻力提升 → 肿瘤倾向留在胰腺内、边界浸润被抑制
- **直接决定 mask**（score 中的 -w_B·B_P 项）

### 4. 排除场 E(x)（excluded bitmask）
- **输入**：解剖场
- **影响**：导管/血管 lumen 体素 score = -INF（**硬约束**）→ 肿瘤永远不占据
- **直接决定 mask**（kernel 检查 excluded）

### 5. 压力场 P(x→y)（kernel 内部）
- **来源**：CA 每步，细胞成功占据邻居后记录方向压力
- **影响**：已有生长方向的压力残留 → 下一轮同方向 score 加权 → **方向惯性**
- **直接决定 mask**（score 中的 +w_P·P 项，肿瘤沿已建立方向延伸）

### 6. CA score 汇总（kernel，每步每候选体素 y）
```
S(x→y) = -w_R·R(y)  - w_B·B_P(y)  + w_P·P(x→y)  + w_I·c_inv  + ε
         └─阻力场┘   └─边界场┘     └─压力场┘      └─侵袭系数┘
softmax(S) → 概率 → 是否占据 y
```
**这就是"场 → mask"的物理接口**：每个场是 score 的加权项，softmax 决定占据。

### 7. 宿主响应场 A（host_response，后向）
- **输入**：肿瘤 state + 上游方向
- **计算**：H = 0.2·H_duct + 0.65·H_prox(上游) + 0.15·H_dur → A 衰减
- **影响**：只改 CT（萎缩外观向脂肪），**不返回 kernel，不影响 mask**
- 明确：A 是 post-hoc，不是双向反馈

### 8. 胰管/接触带响应（后向）
- 胰管液体化：CT = 导管基线-40（病例内）
- 接触带：CT -= 0.3×MAD
- 同样只改 CT，不影响 mask

---

## 三、从"最开始"到 mask 的逐级影响（完整链）

```
CT 体素值 X(x)
  │ z_HU + 梯度归一化
  ▼
阻力场 R(x) ──┐
胰腺 SDF ────→ 边界场 B_P(x) ──┐
解剖检测 ────→ 排除场 E(x) ─────┤
生长方向 ────→ 压力场 P(x→y) ──┤
                              ▼
        CA score(y) = -w_R·R - w_B·B_P + w_P·P + w_I·c_inv
                              ▼ softmax
        每步占据概率 → 增殖/死亡/方向记忆
                              ▼ 迭代 steps 次
        肿瘤 state（≥threshold）
                              ▼
        ★ 肿瘤 mask M_T（阶段 A 输出）
                              ▼
        区域计算 + reason_map（阶段 B 开始）
                              ▼
        A 场/胰管/接触带 → 合成 CT（阶段 B 输出）
```

**一句话**：CT 的密度与梯度 → 阻力场；胰腺几何 → 边界场；解剖 → 排除场；
生长历史 → 压力场；四者加权进 CA score → softmax 逐步占据 → 肿瘤 mask。
mask 完全由前向场决定；宿主响应（A/胰管/接触带）在 mask 定形后只渲染 CT。

---

## 四、诚实边界（沿用审查）

1. **宿主响应是 post-hoc**：A 场不反向改变 CA 生长 → 不是双向反馈；
2. **阻力场是"图像派生代理"**（z_HU+梯度），不是组织硬度测量；
3. **压力场 P 是方向记忆**，不是物理压力；
4. 可选几何形变（位移场）默认关闭，仅 CT 外观默认启用。

---

## 五、代码位置

| 场 | 文件 |
|----|------|
| 解剖场 | `utils.py compute_anatomy_field` |
| 阻力场 | `pdac_anatomy.py build_pdac_resistance` |
| 边界场 | `run_interaction_v2.py build_boundary_field` |
| 排除场 | kernel `interaction.cu` excluded bitmask |
| 压力场 | kernel `interaction.cu` pressure memory |
| CA score | kernel `interaction.cu` softmax selection |
| 宿主 A 场 | `host_response.py` |
| 区域/响应 | `region_response.py` |
| 胰管 | `mpd_dilation.py` |
