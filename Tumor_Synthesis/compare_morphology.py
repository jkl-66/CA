"""形态学对比：真实 PDAC vs 我们生成 vs 原版 CA（球状？）。

指标（量化"不是球"）：
  elongation      = PCA λ1/λ3（>1.5 明显非球）
  sphericity      = (π^(1/3)(6V)^(2/3))/S（=1 球，<0.5 高度不规则）
  convexity       = V / V_convex_hull（<0.9 有凹陷/浸润指）
  surface_irr     = std(distance_to_centroid) / mean（边界起伏）
  坏死比例        = nec / (alive+nec)

对比三组：
  real  : MSD Task07 真实肿瘤 mask（lbl==2）
  ours  : region 版生成（output_region_v2 state >=10）
  p2c   : 原版 CA 存活部分（output_nifti/gradient original）
"""
import os, sys, json
import numpy as np
import nibabel as nib
from scipy.ndimage import label as ndlabel, binary_erosion, binary_closing
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA

MSD = 'G:/JHU_CA/Task07_Pancreas/Task07_Pancreas'
REGION = 'D:/code/JHU_CA/output_region_v2'
GRAD = 'D:/code/JHU_CA/output_nifti/gradient'


def morphology(bin_mask):
    """计算形态指标。返回 dict 或 None（体素太少）。"""
    if bin_mask.sum() < 50:
        return None
    V = bin_mask.sum()
    # 表面积：边界体素数（Marching-cube 近似）
    surf = (bin_mask & ~binary_erosion(bin_mask)).sum()
    spher = (np.pi ** (1/3) * (6 * V) ** (2/3)) / max(surf * 2, 1e-6)
    # 伸长比（PCA）
    zyx = np.argwhere(bin_mask)
    ev = PCA(n_components=3).fit(zyx).explained_variance_
    elong = ev[0] / max(ev[2], 1e-6)
    # 凸性：凸包体积 / 实际体积（近似：每 2D 切片凸包面积和）
    # 用 3D 凸包
    try:
        hull = ConvexHull(zyx)
        V_hull = hull.volume
        conv = V / max(V_hull, 1e-6)
    except Exception:
        conv = np.nan
    # 表面不规则度：质心距离 std/mean
    c = zyx.mean(0)
    d = np.linalg.norm(zyx - c, axis=1)
    irr = d.std() / max(d.mean(), 1e-6)
    # 连通域
    lbl, nf = ndlabel(bin_mask.astype(np.uint8))
    sizes = [(lbl == i).sum() for i in range(1, nf + 1)] if nf else [0]
    return dict(volume=int(V), elongation=float(elong), sphericity=float(spher),
                convexity=float(conv), surface_irr=float(irr),
                components=nf, largest_pct=float(max(sizes) / V * 100))


def collect_real(n=10):
    """MSD 真实肿瘤 mask。"""
    imgs = sorted([f for f in os.listdir(os.path.join(MSD, 'imagesTr'))
                   if f.endswith('.nii.gz') and not f.startswith('.')])
    out = []
    for f in imgs:
        if len(out) >= n:
            break
        lbl = nib.load(os.path.join(MSD, 'labelsTr', f))
        m = np.asarray(lbl.dataobj, dtype=np.int32)
        if (m == 2).sum() > 100:
            r = morphology(m == 2)
            if r:
                r['name'] = f
                out.append(r)
    return out


def collect_ours():
    """region 版生成（TCIA）。"""
    out = []
    for seed in [42, 7]:
        for steps in [60, 80]:
            d = os.path.join(REGION, f'region_S{steps}_seed{seed}')
            if not os.path.exists(os.path.join(d, 'state.nii.gz')):
                continue
            st = nib.load(os.path.join(d, 'state.nii.gz')).get_fdata()
            tumor = (st >= 10) & (st < 160)
            r = morphology(tumor)
            if r:
                r['name'] = f'ours_S{steps}_seed{seed}'
                out.append(r)
    return out


def collect_p2c():
    """原版 CA（存活部分，S200 seed42/7/123）。"""
    out = []
    for seed in [42, 7, 123]:
        d = os.path.join(GRAD, f'original_S200_seed{seed}')
        if not os.path.exists(os.path.join(d, 'state.nii.gz')):
            continue
        st = nib.load(os.path.join(d, 'state.nii.gz')).get_fdata()
        alive = (st >= 10) & (st < 160)
        r = morphology(alive)
        if r:
            r['name'] = f'p2c_S200_seed{seed}'
            out.append(r)
    return out


def summarize(rows, label):
    if not rows:
        print(f"{label}: 无数据")
        return {}
    keys = ['elongation', 'sphericity', 'convexity', 'surface_irr', 'largest_pct']
    s = {}
    for k in keys:
        vals = [r[k] for r in rows if not np.isnan(r[k])]
        if vals:
            s[k] = dict(mean=float(np.mean(vals)), std=float(np.std(vals)),
                        lo=float(np.min(vals)), hi=float(np.max(vals)))
    print(f"\n=== {label} (n={len(rows)}) ===")
    for k in keys:
        if k in s:
            print(f"  {k:<14} mean={s[k]['mean']:.2f}±{s[k]['std']:.2f} "
                  f"range=[{s[k]['lo']:.2f},{s[k]['hi']:.2f}]")
    return s


def main():
    real = collect_real(10)
    ours = collect_ours()
    p2c = collect_p2c()
    print(f"真实: {len(real)}, 我们: {len(ours)}, 原版: {len(p2c)}")
    s_real = summarize(real, '真实 PDAC (MSD)')
    s_ours = summarize(ours, '我们生成 (region 版)')
    s_p2c = summarize(p2c, '原版 CA (存活)')
    # 保存
    with open('morphology_compare.json', 'w') as f:
        json.dump(dict(real=real, ours=ours, p2c=p2c), f, indent=1, default=str)
    print("\n保存 morphology_compare.json")


if __name__ == '__main__':
    main()
