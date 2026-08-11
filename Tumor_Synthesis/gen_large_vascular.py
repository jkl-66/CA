"""大肿瘤 + 血管侵犯验证（Phase 1-2）。

生成 S250 大肿瘤（突破允许），验证：
  1. 肿瘤尺寸 2-5cm
  2. 沿血管周围生长（血管环带内的肿瘤比例）
  3. 血管包绕角（>180° = 侵犯征象, NCCN）
  4. 血管 lumen 保持开放（不被肿瘤填塞）
"""
import os, sys, json
import numpy as np, torch, SimpleITK as sitk
os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';' + os.environ.get('PATH', ''))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "."))
from run_interaction_v2 import run_bidirectional
from utils import compute_anatomy_field
from scipy.ndimage import binary_dilation, distance_transform_edt

DATA_DIR = 'G:/JHU_CA'
OUT = 'D:/code/JHU_CA/output_large_tumor'
os.makedirs(OUT, exist_ok=True)


def wrapping_angle(tumor, vessel_lumen):
    """血管包绕角：肿瘤接触体素绕血管轴的方位角最大连续弧长。

    简化（无血管中心线先验）：用血管质心为轴心，计算肿瘤-血管接触
    体素（vessel dilation 1 环带内肿瘤）的方位角分布，最大连续弧长。
    返回角度（度）。
    """
    if not vessel_lumen.any() or not tumor.any():
        return 0.0
    peri = binary_dilation(vessel_lumen, iterations=1) & (vessel_lumen == 0)
    contact = tumor & peri
    if contact.sum() < 5:
        return 0.0
    # 血管质心（接触面中心）
    c = np.mean(np.argwhere(contact), axis=0)
    vc = np.mean(np.argwhere(vessel_lumen), axis=0)
    # 方位角：绕血管主轴（PCA）投影到垂直平面
    from sklearn.decomposition import PCA
    vz = np.argwhere(vessel_lumen)
    if len(vz) > 3:
        axis = PCA(n_components=3).fit(vz).components_[0]
    else:
        axis = np.array([0, 0, 1.0])
    # 垂直平面基（u, w）
    u = np.cross(axis, np.array([1, 0, 0])); 
    if np.linalg.norm(u) < 0.1:
        u = np.cross(axis, np.array([0, 1, 0]))
    u = u / np.linalg.norm(u)
    w = np.cross(axis, u)
    # 接触体素相对血管质心的方位角
    rel = np.argwhere(contact) - vc
    angs = np.degrees(np.arctan2(rel @ w, rel @ u)) % 360
    angs = np.sort(angs)
    # 最大连续弧长（环状）
    gaps = np.diff(np.concatenate([angs, [angs[0] + 360]]))
    max_arc = 360 - gaps.max()
    return float(max_arc)


def main():
    ct = sitk.ReadImage(f'{DATA_DIR}/nifti/PANCREAS_0001.nii.gz')
    lbl = sitk.ReadImage(f'{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz')
    img = sitk.GetArrayFromImage(ct).astype(np.float32)
    mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
    if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]
    zs, ys, xs = np.where(mask > 0)
    z0,z1 = max(zs.min()-5,0), min(zs.max()+6, img.shape[0])
    y0,y1 = max(ys.min()-5,0), min(ys.max()+6, img.shape[1])
    x0,x1 = max(xs.min()-5,0), min(xs.max()+6, img.shape[2])
    ct_crop = img[z0:z1, y0:y1, x0:x1].copy()
    mask_crop = mask[z0:z1, y0:y1, x0:x1]
    sel = (mask_crop > 0)
    anatomy = compute_anatomy_field(ct_crop, mask_crop, sel, 20, 100, 160)
    vessel = anatomy == 2
    from sklearn.decomposition import PCA
    pan = np.argwhere(sel); v = PCA(n_components=3).fit(pan).components_[0]
    hp = pan[pan @ v > np.percentile(pan @ v, 80)]
    sp = hp[len(hp)//2]

    print("=== 大肿瘤 + 血管侵犯（S250, 突破允许）===")
    results = []
    for seed in [42, 7, 123]:
        res = run_bidirectional(ct_crop, mask_crop, sel, steps=250, bidirectional=True,
                                seed=seed, head_at_low_axis=False, seed_override=sp,
                                early_mode=False)  # 允许突破
        st = res['state']
        tumor = (st >= 10) & (st < 160)
        n = tumor.sum()
        d = 2 * (3 * n * 0.859**3 / (4 * np.pi))**(1/3)
        nec = (st == -1).sum()
        break_out = (tumor & ~sel).sum()
        # 血管包绕
        ang = wrapping_angle(tumor, vessel)
        # 血管 lumen 被肿瘤填塞？
        fill = (tumor & vessel).sum()
        peri_tumor = (tumor & binary_dilation(vessel, iterations=1) & (vessel == 0)).sum()
        results.append(dict(seed=seed, tumor_vox=n, diam_mm=round(d,1),
                            nec=int(nec), breakthrough=int(break_out),
                            wrap_angle=round(ang,1), lumen_fill=int(fill),
                            peri_tumor_vox=int(peri_tumor)))
        print(f"seed{seed}: d={d:.1f}mm nec={nec} 突破={break_out} "
              f"包绕角={ang:.0f}° lumen填塞={fill} 血管周围肿瘤={peri_tumor}")

    with open(os.path.join(OUT, 'large_tumor_stats.json'), 'w') as f:
        json.dump(results, f, indent=1, default=str)
    print(f"\n输出: {OUT}/large_tumor_stats.json")
    print("参考: 血管侵犯 = 包绕角>180° (NCCN); lumen 应保持开放(填塞≈0)")


if __name__ == '__main__':
    main()
