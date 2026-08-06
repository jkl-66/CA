# 病患因素编码 —— 文献归因风险比

## 数据来源
American Cancer Society, *Pancreatic Cancer Risk Factors*, 2025.
https://www.cancer.org/cancer/types/pancreatic-cancer/causes-risks-prevention/risk-factors.html

Literature references cited by ACS: Cancer Facts & Figures 2023;
Lucenteforte et al. *Ann Oncol* 2012; SEER 1975-2015.

## 编码参数

| 因素 | RR | 来源 | 编码 |
|------|-----|------|------|
| 吸烟 vs 不吸烟 | 2.0 | ACS 2025 | smoker=2.0, nonsmoker=1.0 |
| 肥胖 BMI>=30 | 1.2 | ACS 2025 | bmi_obese=1.2 |
| 糖尿病 | 1.5 | ACS 2025 | diabetes=1.5 |
| 性别男 vs 女 | 1.2 | ACS 2025 | sex_male=1.2 |
| 年龄 | 每10岁风险±30% | SEER 2018 | scale=0.3/10yr, base=70 |

## 实现方式

```
综合乘数 = Π(各因素RR)
grow_per_cell = round(综合乘数)  # 至少为1

CA中: 每个细胞每步尝试 grow_per_cell 次分裂
```

## 验证结果

| 档案 | 乘数 | raw肿瘤 | 风险排序 |
|------|------|---------|---------|
| 45y F 非吸烟 BMI正常 无DM | 0.50 | 31,618 | 低 |
| 60y M 吸烟 BMI偏高 无DM | 1.68 | 43,644 | 中 |
| 75y M 吸烟 肥胖 有DM | 4.97 | 96,186 | 高 |
