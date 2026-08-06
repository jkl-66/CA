# V3.1 重构 —— 定位与修改确认

> 依据外部审查（676 行），将系统明确定位为 **Host-Response-Aware PDAC Phenotype
> Generator**，并完成最小 V3.1 修改。不宣称"双向交互场 CA"或"物理世界模型"。

## 1. 定位（一句话）

> 在完全保留 Pixel2Cancer 肿瘤生长基线（P2C-Exact）的基础上，将肿瘤 mask
> 转换为结构化区域状态，并生成 PDAC 特异的胰腺实质、主胰管与肿瘤周边响应，
> 从而形成不仅包含病灶本身、还包含相关间接征象的早期困难表型。

与 Pixel2Cancer 差异：
- P2C: tumor only
- Ours: tumor + host-associated phenotype

## 2. V3.1 修改清单（审查 12 节 → 实现）

| 审查建议 | 实现 |
|---------|------|
| 1. 固定原版基线 | `grow_tumor_original` 逐行复制官方（gen_region_v2.py），P2C-Exact 对照保留 |
| 2. 早期表型采样器 | `phenotypes.py`：E0 occult / E1 atrophy_dominant / E2 duct_dominant / E3 small_mass / E4 combined(5%)，不再固定组合 |
| 3. 删除 RR→c_inv | `run_interaction_v2.py`：c_inv_eff = p['c_inv'] 固定；patient_info 仅作患者级先验占位，所有演示脚本移除传参 |
| 4. 萎缩拆分 | `region_response.py`：`atrophy_appearance`（HU/脂肪替代样响应），不称真实形态萎缩；几何形变独立（eval_deformation，默认关） |
| 5. 胰管命名/边界 | `mpd_dilation.py`：fluid_hu=None → 病例内（导管基线-40）；上游约束 + pancreas_mask 限制；reason_map 优先级 vessel>duct |
| 6. 区域多通道+reason_map | `build_regions` 多通道 mask；`compute_reason_map` 固定优先级：vessel→duct→necrosis→viable→atrophy→peri→unchanged |
| 7. 病例内 HU | `compute_region_stats`：胰腺/脂肪 median-MAD；萎缩 ΔHU=fat-pan（病例内） |

## 3. 验证结果

- **区域回归**：unchanged 区 max|ΔHU|=0.0000、修改体素 100% 有 reason_map 原因（4 样本）
- **几何形变**：fold_frac=0.0（无折叠），默认关闭不影响结果
- **病例内液体**：fluid_hu=None → 液体区 = 导管基线-40
- **表型采样**：15 组覆盖 E0(4-6mm 无胰管)/E1(萎缩主导)/E2(导管主导)/E3(10-14mm)

## 4. 命名规范（审查要求）

- `atrophy_appearance`：实质衰减/脂肪替代样外观响应（默认）
- `atrophy_deformation`：真实几何变薄（需位移场+Jacobian+厚度变化，默认关闭）
- `duct_dilated`：上游管腔几何扩张 + 液体化（满足中心线/边界约束时）
- `small T1-like mass phenotype`：6-20mm 小肿块（不称完整 T1 分期）
- `synthetic visibility proxy`：检测分数（不是医学有效性证明）

## 5. 当前身份边界（诚实声明）

| 判断 | 结论 |
|------|------|
| 代码架构 | 清晰，保留 |
| 原版复现 | P2C-Exact 基线有价值 |
| 区域响应 | 当前真正的增量 |
| 双向宿主响应 | **未实现**（post-hoc region response） |
| 患者 RR 控制侵袭 | 已删除 |
| 早筛意义 | 有潜力，需真实小 PDAC/诊断前 CT 验证 |
| 论文定位 | PDAC 特异宿主响应生成器（非物理世界模型） |

## 6. 代码位置

- `gen_region_v2.py`：主流程（P2C-Exact 基线 + 区域响应）
- `region_response.py`：区域计算 + reason_map + 病例统计
- `phenotypes.py`：表型采样器
- `gen_early_full.py`：早期表型生成（E0-E4）
- `mpd_dilation.py`：上游胰管扩张（病例内液体）
- `eval_deformation.py`：可选几何形变（默认关）
