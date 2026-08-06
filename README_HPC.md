# HPC 运行说明

## 环境
```bash
conda create -n jkl python=3.11
conda activate jkl
pip install -r requirements.txt
pip install -e Tumor_Synthesis/cellular   # 编译 CUDA kernel
```

## 数据
- TCIA 胰腺：`G:/JHU_CA/nifti/PANCREAS_0001.nii.gz` + `labels/.../label0001.nii.gz`
- MSD Task07：`G:/JHU_CA/Task07_Pancreas/Task07_Pancreas/`（281 例）

## 运行
```bash
# 1. 单病例 region 版（原版 CA + 区域响应）
python Tumor_Synthesis/gen_region_v2.py

# 2. 早期表型（E0-E4 采样）
python Tumor_Synthesis/gen_early_full.py

# 3. 多病例验证（MSD 12 例）
python Tumor_Synthesis/gen_multicase.py

# 4. 原版复现验证
python Tumor_Synthesis/verify_original_repro.py
```

## 注意
- CUDA kernel 需先编译（`pip install -e Tumor_Synthesis/cellular`）
- 原版 GPU kernel 用 clock64 → 结果非确定性（原版特性）
- 输出目录 `output_*/` 不入 git（HPC 本地生成）
