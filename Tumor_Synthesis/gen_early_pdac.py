"""早期 PDAC 表型生成器：生成 T1 期小肿瘤 + 可选宿主萎缩。

定位：辅助早癌检测（zongwei zhou 方向）——真实数据中 T1 期早期肿瘤
+ 肿瘤诱导的局灶性宿主萎缩极度稀缺，我们通过 CA 生成这些"困难样本"。

表型设计（早期 PDAC，AJCC T1 ≤2cm）：
  - early_no_host:  小肿瘤（<2cm），无宿主响应（占大多数早期病例）
  - early_atrophy:  小肿瘤 + 局灶性胰腺萎缩（约 20-30% 早期病例有此征象）
  - early_duct:     小肿瘤贴近导管（接触/狭窄征象，部分病例）
  
运行：python gen_early_pdac.py
输出：output_early_pdac/{phenotype}_seed{seed}_{mask,ct,state,A}.nii.gz + 统计 json
"""
import os, sys, json
import numpy as np
import torch
import SimpleITK as sitk
from scipy.ndimage import label as ndlabel
from sklearn.decomposition import PCA

os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';'
    + os.environ.get('PATH', ''))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
from run_interaction_v2 import run_bidirectional
from export_3d import smooth_tumor_mask, save_3d_outputs
from utils import compute_anatomy_field

DATA_DIR = "G:/JHU_CA"
OUT = "D:/code/JHU_CA/output_early_pdac"
os.makedirs(OUT, exist_ok=True)

# 早期表型：steps 控制肿瘤大小（T1 ≤2cm ≈ 等效球径 <23 vox）
PHENOTYPES = {
    'early_no_host':  dict(steps=80,  bidirectional=False, desc="小肿瘤，无宿主响应"),
    'early_atrophy':  dict(steps=150, bidirectional=True,  desc="早期肿瘤 + 局灶性萎缩 (20mm, 1.7%)"),
    'early_duct':     dict(steps=80,  bidirectional=False, desc="小肿瘤贴导管（seed_override 导管）"),
}
SEEDS = [42, 7, 123, 2024, 777]


def eq_diam(n_vox, spacing=0.859):
    return 2 * (3 * n_vox * spacing**3 / (4 * np.pi)) ** (1/3)


def main():
    ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
    lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
    img = sitk.GetArrayFromImage(ct).astype(np.float32)
    mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
    if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]
    zs, ys, xs = np.where(mask > 0)
    z0, z1 = max(zs.min()-5,0), min(zs.max()+6, img.shape[0])
    y0, y1 = max(ys.min()-5,0), min(ys.max()+6, img.shape[1])
    x0, x1 = max(xs.min()-5,0), min(xs.max()+6, img.shape[2])
    ct_crop = img[z0:z1, y0:y1, x0:x1].copy()
    mask_crop = mask[z0:z1, y0:y1, x0:x1]
    sel = (mask_crop > 0)
    anatomy = compute_anatomy_field(ct_crop, mask_crop, sel, 20, 100, 160)
    duct_coords = np.argwhere(anatomy == 1)

    stats = {"meta": {"case": "PANCREAS_0001", "spacing_mm": 0.859,
                       "crop": [int(z1-z0), int(y1-y0), int(x1-x0)]},
             "phenotypes": {}}

    print("=== 早期 PDAC 表型生成 ===")
    for phen, cfg in PHENOTYPES.items():
        stats["phenotypes"][phen] = {"desc": cfg["desc"], "seeds": {}}
        for seed in SEEDS:
            # early_duct: seed_override 到导管（贴导管表型）
            seed_ov = None
            if phen == 'early_duct' and len(duct_coords):
                rng = np.random.default_rng(seed)
                seed_ov = tuple(duct_coords[rng.integers(len(duct_coords))])
            res = run_bidirectional(ct_crop, mask_crop, sel,
                                    steps=cfg["steps"], bidirectional=cfg["bidirectional"],
                                    seed=seed, seed_override=seed_ov)
            s = res['state']
            tumor, _ = smooth_tumor_mask(s, threshold=10, sigma=0.8)
            tumor[~sel] = 0
            A = res['host'].A if res['host'] else None
            n = tumor.sum()
            d = eq_diam(n)
            # 萎缩量（mm3 + 占胰腺%）
            if A is not None:
                atr = (A < 0.8) & sel
                atr_vol = atr.sum() * 0.859**3
                atr_frac = atr.sum() / sel.sum() * 100
            else:
                atr_vol, atr_frac = 0.0, 0.0
            # 形态
            tz, ty, tx = np.where(tumor > 0)
            elong = PCA(n_components=3).fit(np.stack([tz,ty,tx],axis=1)).explained_variance_[0] / \
                    PCA(n_components=3).fit(np.stack([tz,ty,tx],axis=1)).explained_variance_[-1] if len(tz)>3 else 1.0
            # 保存 3D
            save_3d_outputs(OUT, f"{phen}_seed{seed}", ct_crop, mask_crop, s,
                            tumor, A_field=A, delta_hu=None)
            rec = dict(tumor_vox=n, eq_diam_mm=round(d,1), elongation=round(elong,2),
                       atrophy_vox=int(atr.sum()) if A is not None else 0,
                       atrophy_vol_mm3=round(atr_vol,1), atrophy_frac_pct=round(atr_frac,2))
            stats["phenotypes"][phen]["seeds"][str(seed)] = rec
            print(f"  {phen} seed={seed}: tumor={n}vox d={d:.0f}mm elong={elong:.2f} "
                  f"atrophy={rec['atrophy_vox']}vox ({rec['atrophy_frac_pct']:.1f}%)")

    with open(os.path.join(OUT, "early_pdac_stats.json"), "w") as f:
        json.dump(stats, f, indent=2, default=str)
    print(f"\n统计: {OUT}/early_pdac_stats.json")


if __name__ == "__main__":
    main()
