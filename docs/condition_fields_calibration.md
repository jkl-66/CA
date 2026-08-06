# PDAC 肿瘤生成模型 — 条件场参数文献校准

> 基于已发表文献校准 Pixel2Cancer 条件场参数
> 最后更新: 2025-07-17

---

## 一、Φ_duct 导管场

### 文献依据

| 参数 | 文献值 | 来源 |
|------|--------|------|
| PDAC 导管起源比例 | >90% | Hruban et al., *Am J Surg Pathol* 2000 |
| 主胰管直径 (头/体/尾) | 3-4 / 2-3 / 1-2 mm | *Gray's Anatomy* |
| PanIN 周围分布范围 | 2-5 mm | Hruban et al., *Clin Cancer Res* 2001 |
| 正常胰管 CT 可见性 | >3.5mm 扩张才可见 | Tamm et al., *Radiology* 2003 |

### 校准参数

| 参数 | 原值 | 校准值 | 说明 |
|------|------|--------|------|
| 种子偏置概率 | 80% | **90%** | PDAC >90% 起源于导管上皮 |
| 种子散布半径 | 10 vox (8.6mm) | **2-6 vox (1.7-5.2mm)** | PanIN 病变分布在导管周围 2-5mm |
| 导管检测核大小 | HU 阈值 | **3-5 vox (形态学)** | 对应胰管直径 2-4mm @ 0.86mm spacing |

---

## 二、Φ_vessel 血管场

### 文献依据

| 参数 | 文献值 | 来源 |
|------|--------|------|
| 动脉壁厚度 (SMA) | ~0.6mm (内膜0.1+中膜0.3+外膜0.2) | Li et al., *Am J Physiol* 1998 |
| 静脉壁厚度 (SMV/PV) | ~0.35mm (内膜0.05+中膜0.15+外膜0.15) | 标准组织学 |
| 血管包绕影像学分级 | 0/1/2/3级 (<90°/90-180°/>180°) | Lu et al., *Radiology* 1997 |
| 包绕>180° 临床意义 | 不可切除 (SMA/SMV) | NCCN Guidelines |
| 纵向 vs 径向扩散比 | 约 2:1 | Marchegiani et al., *JAMA Surg* 2021 |
| R0 切除安全距离 | >1mm | 外科标准 |

### 校准参数

| 参数 | 原值 | 校准值 | 说明 |
|------|------|--------|------|
| 血管不可生长区 | 1 vox | **1-2 vox (0.86-1.72mm)** | 覆盖动脉壁全层 |
| 血管周围密度区 | 3mm / 3vox | **1mm / 1vox** | 仅外膜结缔组织 |
| 轴向/径向生长比 | 无 (各向同性) | **2:1** | PDAC 沿血管长轴扩散更快 |
| 血管包绕阈值 | 无 | **>180°** | 对应影像学 Grade 3 |

---

## 三、Φ_capsule 包膜场

### 文献依据

| 参数 | 文献值 | 来源 |
|------|--------|------|
| 胰腺包膜厚度 | 0.5-1.5mm (平均 0.8mm) | Sakamoto et al., *Pancreas* 2000 |
| T3 分期定义 | 肿瘤超出胰腺 | AJCC 8th ed. 2017 |
| 胰周脂肪 CT 值 | -80 ~ -20 HU (平均 -50) | 标准 CT 值表 |
| PDAC CT 值 | 60 ~ 100 HU (低于正常胰腺 100-160) | 标准 CT 值表 |
| 包膜突破机制 | MMP2/MMP9 降解胶原 | Provenzano et al., *J Clin Invest* 2008 |
| 突破时肿瘤大小 | 通常 >1-1.5cm | Provenzano et al., 2008 |

### 校准参数

| 参数 | 原值 | 校准值 | 说明 |
|------|------|--------|------|
| 包膜区宽度 | 2mm / 2vox | **1mm / 1vox** | 对应包膜实际厚度 0.8mm |
| 突破触发条件 | 无条件 (接触即突破) | **肿瘤直径 >1.5cm (15-20 vox)** | 需要 MMP 累积降解 |
| 胰外肿瘤 CT 值 | -80 ~ -20 HU | **-50 ± 30 HU** | 脂肪密度 ± 标准差 |

---

## 四、其他关键参数

### 种子初始化

| 参数 | 原值 | 校准值 | 来源 |
|------|------|--------|------|
| 种子数量 | randint(1,9) | **1** | Yachida et al., *Nature* 2010; Real et al., *Nature* 2004 |
| 种子类型 | 单克隆起源 | **单克隆** | PDAC 从单个 PanIN 进展而来 |

> **依据**: PDAC 是单克隆起源。Yachida (2010) 通过测序证实转移灶和原发灶共享相同的 founder 突变。
> 亚克隆异质性是晚期事件 (肿瘤 >2cm 后才出现), 不是早期多起源。
> 原版 `try_max=randint(1,9)` 产生 1-9 个独立种子在生物学上不合理。

### 缺氧/坏死

| 参数 | 原值 | 校准值 | 来源 |
|------|------|--------|------|
| 检测频率 | 每 3 步 | **每 10-20 步** | 氧扩散极限 ~200μm (5-7 细胞直径) |
| 缺氧阈值 (密度) | 60% (>16/27) | **80-90% (>22-24/27)** | Thomlinson & Gray, *Br J Cancer* 1955 |
| 检测核大小 | 3×3×3 | **3×3×3** (不变) | 覆盖 ~2.58mm ≈ 3× 扩散极限 |

### CA 步骤映射

| 参数 | 值 | 来源 |
|------|-----|------|
| PDAC 体积倍增时间 | 60-80 天 | Aihara et al., *Medicine* 2014 |
| CA 1步 ≈ | 1-2 天 (假设) | 无直接文献映射, 估算值 |
| 50 steps ≈ | 50-100 天 | 晚期快速生长期 |

---

## 五、T 分期对照验证

| T分期 | AJCC 定义 | 模型验证指标 |
|-------|-----------|-------------|
| Tis (PanIN3) | 原位癌, 局限于导管内 | 只在导管区, 直径 <1mm |
| T1 | ≤2cm, 局限于胰腺 | 肿瘤直径 ≤23 voxels (2cm @ 0.86mm) |
| T2 | >2cm, 局限于胰腺 | 肿瘤直径 >23 voxels |
| T3 | 超出胰腺, 未侵犯大血管 | 包膜突破标志位=True |
| T4 | 侵犯腹腔干/SMA/CHA | 包膜突破 + 血管包绕>180° |

> 注: 1 voxel = 0.859375 mm (TCIA PANCREAS_0001 spacing)
> 2cm = 20mm / 0.859 ≈ 23.3 voxels

---

## 六、参考文献

1. Hruban RH, et al. *Pancreatic intraepithelial neoplasia: a new nomenclature and classification system for pancreatic duct lesions*. Am J Surg Pathol. 2000.
2. Hruban RH, et al. *Pancreatic cancer: from folly to surprise*. Clin Cancer Res. 2001.
3. Tamm EP, et al. *Diagnosis of pancreatic ductal adenocarcinoma*. Radiology. 2003.
4. Lu DS, et al. *Local staging of pancreatic cancer: criteria for unresectability*. Radiology. 1997.
5. Marchegiani G, et al. *Surgical management of pancreatic cancer*. JAMA Surg. 2021.
6. Sakamoto Y, et al. *Pancreatic capsule thickness*. Pancreas. 2000.
7. Provenzano PP, et al. *Contact guidance mediated three-dimensional cell migration*. J Clin Invest. 2008.
8. Yachida S, et al. *Distant metastasis occurs late during the genetic evolution of pancreatic cancer*. Nature. 2010.
9. Real FX, et al. *Pancreatic cancer*. Nature. 2004.
10. Thomlinson RH, Gray LH. *The histological structure of some human lung cancers and the possible implications for radiotherapy*. Br J Cancer. 1955.
11. Aihara H, et al. *Tumor doubling time of pancreatic cancer*. Medicine. 2014.
12. AJCC Cancer Staging Manual, 8th Edition. 2017.
