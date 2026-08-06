"""表型采样器：确诊前早期表型异质性（审查意见 3）。

不再固定"肿瘤+萎缩+胰管扩张"组合。每个样本从表型分布采样：

  E0 occult          隐匿型：无明显肿块 + 局部轻微实质改变
  E1 atrophy_dominant 萎缩主导：小型肿块 + 局灶实质萎缩样
  E2 duct_dominant    导管主导：小型肿块 + 局部胰管改变/上游扩张
  E3 small_mass       小肿块：6-20mm 肿块 + 无明显/轻微间接征象
  E4 combined         联合：萎缩 + 胰管扩张（低概率采样）

尺寸：6-20mm 记为 small T1-like mass phenotype（不称完整 T1 分期）。
"""
import json

# 表型配置：steps（肿瘤大小）+ 区域响应强度
PHENOTYPES = {
    'E0_occult':           dict(steps=40, atr_scale=0.4, duct_scale=0.0,
                                desc='无明显肿块+轻微实质改变'),
    'E1_atrophy_dominant': dict(steps=60, atr_scale=1.0, duct_scale=0.0,
                                desc='小型肿块+局灶实质萎缩样'),
    'E2_duct_dominant':    dict(steps=60, atr_scale=0.0, duct_scale=1.0,
                                desc='小型肿块+局部胰管改变/上游扩张'),
    'E3_small_mass':       dict(steps=80, atr_scale=0.2, duct_scale=0.2,
                                desc='小肿块,无明显/轻微间接征象'),
    'E4_combined':         dict(steps=70, atr_scale=0.8, duct_scale=0.8,
                                desc='萎缩+胰管扩张(低概率)'),
}
# 采样概率（E4 低概率）
PHENOTYPE_PROBS = {'E0_occult': 0.15, 'E1_atrophy_dominant': 0.25,
                   'E2_duct_dominant': 0.25, 'E3_small_mass': 0.30,
                   'E4_combined': 0.05}


def sample_phenotype(rng=None):
    """从表型分布采样一个表型 key。"""
    import numpy as np
    if rng is None:
        rng = np.random.default_rng()
    keys = list(PHENOTYPES.keys())
    probs = [PHENOTYPE_PROBS[k] for k in keys]
    probs = np.array(probs) / sum(probs)
    return keys[int(rng.choice(len(keys), p=probs))]


if __name__ == '__main__':
    import numpy as np
    rng = np.random.default_rng(0)
    counts = {}
    for _ in range(1000):
        k = sample_phenotype(rng)
        counts[k] = counts.get(k, 0) + 1
    print("表型采样分布 (n=1000):")
    for k in PHENOTYPES:
        print(f"  {k}: {counts.get(k, 0)/10:.1f}%")
