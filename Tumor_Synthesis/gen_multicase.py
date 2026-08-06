"""多病例 region 版批量验证（MSD Task07 子集）。

对每例运行原版 CA + 区域响应，统计：
  肿瘤尺寸分布（vs 文献早期 PDAC）
  萎缩外观 / 胰管响应体积
  区域 reason_map 覆盖率
"""
import os, sys, json, random
import numpy as np, torch, nibabel as nib
os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(torch.__file__), 'lib') + ';' + os.environ.get('PATH', ''))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "."))

DATA = 'G:/JHU_CA/Task07_Pancreas/Task07_Pancreas'
OUT = 'D:/code/JHU_CA/output_multicase'
os.makedirs(OUT, exist_ok=True)


def load_case(fname):
    """加载 MSD 病例：返回 img (float32, HU), mask (int), spacing。"""
    img = nib.load(os.path.join(DATA, 'imagesTr', fname))
    lbl = nib.load(os.path.join(DATA, 'labelsTr', fname))
    i = np.asarray(img.get_fdata(), dtype=np.float32)
    m = np.asarray(lbl.get_fdata(), dtype=np.int32)
    sp = img.header.get_zooms()[:3]
    # MSD CT 是 uint16 有 slope/intercept → 转 HU
    hdr = img.header
    slope = float(hdr['scl_slope']) if 'scl_slope' in hdr and hdr['scl_slope'] else 1.0
    inter = float(hdr['scl_inter']) if 'scl_inter' in hdr and hdr['scl_inter'] else 0.0
    i = i * slope + inter
    return i, m, sp


def run_one(fname, seed=42, steps=80):
    """单例：全图 → 原版 CA + 区域响应（pipeline 内部 crop）→ 统计。"""
    img, mask, sp = load_case(fname)
    if (mask == 1).sum() < 100 or (mask == 2).sum() < 50:
        return None
    # 原版流程假设 HU∈[0,160]（P2C 预处理）：胰腺 HU 归一化
    pan_hu = img[np.isin(mask, [1, 2])]
    lo, hi = np.percentile(pan_hu, [2, 98])
    img_norm = np.clip((img - lo) / max(hi - lo, 1e-6) * 160, 0, 160)
    img_norm[np.isin(mask, [1, 2]) == False] = 160

    import gen_region_v2 as G
    # 种子（全图坐标，60% 头）→ 转 crop 相对坐标
    from sklearn.decomposition import PCA
    sel = np.isin(mask, [1, 2])
    pan = np.argwhere(sel)
    v = PCA(n_components=3).fit(pan).components_[0]
    proj = pan @ v
    rng = np.random.default_rng(seed)
    pool = pan[proj > np.percentile(proj, 80)] if rng.random() < 0.6 else pan[proj < np.percentile(proj, 20)]
    sp_full = pool[int(rng.integers(0, len(pool)))]
    # pipeline 内部 crop = 胰腺 bbox；转相对坐标
    org = np.where(np.isin(mask, [1, 2]))
    mz, my, mx = np.min(org[0]), np.min(org[1]), np.min(org[2])
    sp_rel = (int(sp_full[0] - mz), int(sp_full[1] - my), int(sp_full[2] - mx))

    # pipeline 内部会 crop 胰腺 bbox；传全图 + 相对 seed
    r = G.run_region_pipeline(img_norm, mask, steps=steps, seed=seed, seed_override=sp_rel)
    st = r['state']
    tumor = (st >= 10) & (st < 160)
    n = int(tumor.sum())
    dz, dy, dx = sp
    vol = n * (dz * dy * dx)
    eq_diam = 2 * (3 * vol / (4 * np.pi))**(1/3)
    rm = r['reason_map']
    atr = int((rm == 3).sum())
    dd = int((rm == 4).sum())
    peri = int((rm == 6).sum())
    return dict(fname=fname, tumor_vox=n, eq_diam_mm=round(eq_diam, 1),
                spacing=[round(s, 3) for s in sp],
                atrophy_appearance_vox=atr, duct_vox=dd, peritumoral_vox=peri,
                seed=seed, steps=steps)


def main():
    imgs = sorted([f for f in os.listdir(os.path.join(DATA, 'imagesTr'))
                   if f.endswith('.nii.gz') and not f.startswith('.')])
    # 取有肿瘤的前 12 例（兼顾时间）
    cases = []
    for f in imgs:
        if len(cases) >= 12:
            break
        m = nib.load(os.path.join(DATA, 'labelsTr', f)).get_fdata()
        if (m == 2).sum() > 100:
            cases.append(f)
    print(f"选取 {len(cases)} 例: {cases}")
    results = []
    for f in cases:
        try:
            r = run_one(f, seed=42, steps=80)
            if r:
                results.append(r)
                print(f"  {f}: d={r['eq_diam_mm']}mm atr={r['atrophy_appearance_vox']} "
                      f"duct={r['duct_vox']} peri={r['peritumoral_vox']}")
        except Exception as e:
            print(f"  {f}: ERROR {e}")
    with open(os.path.join(OUT, 'multicase_stats.json'), 'w') as fo:
        json.dump(results, fo, indent=1)
    # 汇总
    if results:
        ds = [r['eq_diam_mm'] for r in results]
        print(f"\n=== 多病例汇总 (n={len(results)}) ===")
        print(f"肿瘤等效直径: mean={np.mean(ds):.1f}mm, "
              f"range=[{min(ds):.1f},{max(ds):.1f}]")
        print(f"萎缩外观出现: {sum(1 for r in results if r['atrophy_appearance_vox']>0)}/{len(results)}")
        print(f"胰管响应出现: {sum(1 for r in results if r['duct_vox']>0)}/{len(results)}")
    print(f"\n输出: {OUT}/multicase_stats.json")


if __name__ == '__main__':
    main()
