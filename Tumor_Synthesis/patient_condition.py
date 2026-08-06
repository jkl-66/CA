"""病患 condition：将患者因素作为 CA 侵袭性（c_inv）乘数引入。

流行病学依据（ACS 2025, SEER, 文献 RR）：
  吸烟 ×2.0, 肥胖(BMI≥30) ×1.2, 糖尿病 ×1.5, 男性 ×1.2,
  年龄每偏离中位 70 岁 ±30%/10yr

引入方式（非 grow_per_cell，不改变体积而是改变侵袭行为）：
  c_inv_eff = c_inv × Π RR_i
  S(x→y) = -w_R·R(y) - w_B·B_P(y) + w_P·P(x→y) + w_I·c_inv_eff + ε

高风险患者 → 更高侵袭性 → 肿瘤更倾向侵入边界/沿结构扩散，
但肿瘤体积/增殖不受病患因素直接驱动（增殖是 CA 内在规则）。
"""
import numpy as np

# 文献 RR（依据：ACS 2025, Renehan Lancet 2008, Bosetti 2014, SEER）
PATIENT_RR = {
    'smoker': 2.0, 'nonsmoker': 1.0,
    'obese_bmi30': 1.2, 'overweight_bmi25': 1.1, 'normal_bmi': 1.0,
    'diabetes': 1.5, 'no_diabetes': 1.0,
    'male': 1.2, 'female': 1.0,
    'age_base': 70.0, 'age_per10yr': 0.30,  # 每偏离10岁 ±30%
}


def patient_cinv_multiplier(patient_info=None):
    """Compute multiplicative c_inv adjustment from patient info.
    
    Args:
        patient_info: dict with keys age, sex('M'/'F'), smoker(bool),
                      bmi(float), diabetes(bool)
    Returns:
        (multiplier, factors_dict)
    """
    if not patient_info:
        return 1.0, {'baseline': 1.0}
    f = {}
    # 年龄
    age = patient_info.get('age', 70)
    age_f = 1.0 + PATIENT_RR['age_per10yr'] * (age - PATIENT_RR['age_base']) / 10.0
    f['age'] = np.clip(age_f, 0.5, 2.0)
    # 性别
    f['sex'] = PATIENT_RR['male'] if patient_info.get('sex', 'M') == 'M' else PATIENT_RR['female']
    # 吸烟
    f['smoking'] = PATIENT_RR['smoker'] if patient_info.get('smoker', False) else PATIENT_RR['nonsmoker']
    # BMI
    bmi = patient_info.get('bmi', 22)
    f['bmi'] = PATIENT_RR['obese_bmi30'] if bmi >= 30 else (
        PATIENT_RR['overweight_bmi25'] if bmi >= 25 else PATIENT_RR['normal_bmi'])
    # 糖尿病
    f['diabetes'] = PATIENT_RR['diabetes'] if patient_info.get('diabetes', False) else PATIENT_RR['no_diabetes']
    mult = float(np.prod(list(f.values())))
    return mult, f


def apply_patient_cinv(c_inv, patient_info):
    """c_inv_eff = c_inv × patient multiplier."""
    mult, _ = patient_cinv_multiplier(patient_info)
    return c_inv * mult
