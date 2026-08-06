# V3 修复记录：胰腺外软约束（T3 突破）+ 病患 condition 文献转换

## 1. 胰腺外从硬约束改为软约束（V3）

### 问题
原 V2 中 `interaction.cu` kernel 把胰腺外设为**硬排除**（bit3=0x08），肿瘤被强制 100% 留在胰腺内，无法模拟 PDAC 的 T3 期包膜突破/胰周浸润。用户指出"肿瘤应该绕到胰腺外生长"——正确。

### 修改
| 文件 | 修改 |
|------|------|
| `cellular/csrc/interaction.cu` | `excluded[n_idx] & (0x03 \| 0x08)` → `& 0x03`：导管/血管 lumen 仍硬排除；胰腺外(0x08)改为**软约束**，入侵由阻力 + 边界场控制 |
| `pdac_anatomy.py` | `R_ext: r0 = 1.0 → 1.6`（胰腺外起步阻力提高，早期更受限） |
| `gen_gradient_nifti.py` | 移除 `tumor[~sel]=0`（导出不再抹掉胰腺外肿瘤） |

### 验证（seed=42, 同病例）
| 步数 | 肿瘤 vox | 胰腺内 | 突破比例 |
|------|----------|--------|----------|
| S80 | 946 | 92% | **7.9%**（早期基本在胰腺内） |
| S120 | 5,006 | 68% | 31.9% |
| S160 | 13,264 | 49% | 50.7% |
| S200 | 26,259 | 35% | **64.8%**（进展期突破） |
| S250 | 50,655 | 27% | 73.4% |

### 生物学合理性
- 早期（<1.5cm）：肿瘤基本在胰腺内（>90%）——符合 PDAC T1/T2；
- 进展期（3cm+）：突破包膜进入胰周脂肪——符合 T3；
- 突破受 `R_ext`（距离线性惩罚）+ `B_P`（胰腺边界场）共同控制，是**软约束**而非规则开关；
- 导管/血管 lumen 仍硬排除（不可入侵，符合解剖）。

### 待调优
- r0 可进一步调（1.6→2.0）使突破更晚；或引入"体积阈值才允许突破"；
- 突破方向的解剖合理性（PDAC 偏向胰周神经/血管周围）未建模。

## 2. 病患 condition：文献 RR → CA 侵袭性乘数

### 转换公式
```
c_inv_eff = c_inv × Π_i RR_i          （乘性，与流行病学 RR 一致）
S(x→y) = -w_R·R(y) - w_B·B_P(y) + w_P·P(x→y) + w_I·c_inv_eff + ε
```

### 文献 RR 表（`patient_condition.py:PATIENT_RR`）
| 因素 | RR | 文献依据 | 生物学解释（论文表述） |
|------|-----|----------|------------------------|
| 吸烟 | 2.0 | ACS 2025；Bosetti 2014 | 烟草致癌物→K-RAS 突变负荷高→肿瘤更侵袭 |
| 肥胖 BMI≥30 | 1.2 | Renehan *Lancet* 2008 | 内脏脂肪→胰岛素抵抗/IGF-1↑→增殖信号 |
| 超重 BMI≥25 | 1.1 | Renehan 2008 | 同上，程度较轻 |
| 糖尿病 | 1.5 | Bosetti 2014 | 高血糖/胰岛素抵抗→促癌微环境 |
| 男性 | 1.2 | SEER | 发病率性别差异（生物学+暴露因素） |
| 年龄 | ±30%/10yr | SEER/ACS | 年龄↑→突变累积→侵袭性↑ |

### 为什么 RR 可以映射到 c_inv（论文论证要点）
1. **RR 是"暴露 vs 未暴露"的发病率比**——反映该因素提升 PDAC 发生风险的程度；
2. **生物学上**，吸烟/肥胖/糖尿病均通过增加突变、增殖或侵袭信号起作用——这些正是 CA 中 `c_inv`（侵袭性系数）对应的表型维度；
3. **转换是乘性**：多个风险因素独立作用时，流行病学 RR 乘性叠加（近似），CA 侵袭性同样乘性叠加；
4. **不改变增殖/体积**：c_inv 只改变"边界/结构侵入倾向"（score 中的 +w_I·c_inv 项），不改变 `grow_per_cell` 或 CA 增殖规则——所以病患因素影响**形态/浸润**而非单纯体积。

### 论文里的表述建议
> We encoded patient-level risk factors (age, sex, smoking, BMI, diabetes) into
> the cellular-automaton invasiveness coefficient c_inv via multiplicative
> relative risks from the epidemiological literature (ACS 2025; Renehan et al.,
> *Lancet* 2008; Bosetti et al., 2014; SEER). Each RR modulates the invasive
> term in the CA score, so high-risk patients produce tumors with earlier and
> more extensive capsular breakthrough, while proliferation rate is unaffected.

### 局限（必须在论文说明）
- RR 是**人群水平**风险比，映射到**个体 CA 系数**是假设（生物学等价性未验证）；
- 未建模因素交互（如吸烟×糖尿病）的联合效应；
- 数据驱动校准（用带风险标签的真实队列拟合 c_inv）是更严格做法，文献 RR 是 baseline。
