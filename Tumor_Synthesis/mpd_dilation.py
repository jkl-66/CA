"""步骤3：主胰管（MPD）扩张后处理。

文献（Gonda 2024; Toshima 2021）：MPD 扩张/截断是确诊前 ~1.1 年出现的
早期间接征象（11.3-13.6%），机制 = 肿瘤阻塞导管 → 上游胰管扩张。

实现（后处理，不动 CA）：
1. 用现有解剖场检测胰管（HU 10-60 管状结构, compute_anatomy_field duct）
2. 找肿瘤上游的胰管段（沿胰腺长轴，与 H_prox 相同的上游方向）
3. 该段管径扩张（binary_dilation 2-3 vox）+ 管腔低密度（液体 HU ≈ 0-20，
   比胰腺实质低）
4. 输出 dilated_duct_mask + 修改后 CT
"""
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter


def dilate_upstream_duct(ct, duct_mask, tumor_mask, upstream_dir, pancreas_mask,
                         dilate_iter=2, fluid_hu=5.0, transition=2.0):
    """Dilate the pancreatic duct UPSTREAM of the tumor (MPD dilation sign).

    Args:
        ct: (D,H,W) float32 crop CT
        duct_mask: bool, duct lumen (from compute_anatomy_field == 1)
        tumor_mask: bool, tumor occupancy
        upstream_dir: (3,) unit vector along the pancreatic long axis toward
                      the tail (upstream). Must match host_response upstream.
        pancreas_mask: bool
        dilate_iter: how many dilation iterations for the dilated duct
        fluid_hu: HU value for dilated duct lumen (pancreatic juice ~ 0-20)
        transition: sigma for smoothing the dilated-duct CT boundary

    Returns:
        ct_out: modified CT with dilated duct (fluid-filled, low density)
        dilated_mask: bool, dilated duct region (upstream of tumor)
        stat: dict with dilated volume, upstream duct volume
    """
    ct_out = ct.copy().astype(np.float32)
    if not duct_mask.any() or not tumor_mask.any():
        return ct_out, np.zeros_like(duct_mask), dict(dilated=0, upstream_duct=0)

    # 1. upstream duct segment: duct voxels whose projection along upstream_dir
    #    is beyond the tumor plane (upstream side)
    coords_d = np.argwhere(duct_mask)
    c_tum = np.argwhere(tumor_mask).mean(0)
    proj_d = (coords_d - c_tum) @ upstream_dir
    upstream_duct = duct_mask.copy()
    upstream_duct[coords_d[proj_d <= 0, 0], coords_d[proj_d <= 0, 1], coords_d[proj_d <= 0, 2]] = False
    # only within pancreas
    upstream_duct &= pancreas_mask

    if not upstream_duct.any():
        return ct_out, np.zeros_like(duct_mask), dict(dilated=0, upstream_duct=0)

    # 2. dilate the upstream duct segment (MPD dilation = wider duct)
    dilated = binary_dilation(upstream_duct, iterations=dilate_iter) & pancreas_mask
    # exclude tumor region
    dilated &= (tumor_mask == 0)

    # 3. fill dilated duct lumen with fluid density (low HU), smooth edges
    fluid_mask = dilated.astype(np.float32)
    fluid_mask = gaussian_filter(fluid_mask, sigma=transition)
    # baseline duct density (keep it connected to original duct value where present)
    base = np.median(ct[upstream_duct]) if upstream_duct.sum() > 10 else 30.0
    if fluid_hu is None:
        # 病例内：液体化目标 = 导管基线 - 40（低于原导管密度，对应胰液/液体）
        fluid_hu = base - 40.0
    target = float(fluid_hu)  # pancreatic juice / dilated duct is low density
    ct_out[dilated] = target
    # smooth transition at dilated-duct boundary
    ring = binary_dilation(dilated, iterations=1) & (dilated == 0) & pancreas_mask & (tumor_mask == 0)
    if ring.any():
        ct_out[ring] = 0.5 * ct[ring] + 0.5 * target

    stat = dict(dilated=int(dilated.sum()),
                upstream_duct=int(upstream_duct.sum()))
    return ct_out, dilated, stat


def main():
    import os, sys
    import SimpleITK as sitk
    from utils import compute_anatomy_field
    from run_interaction_v2 import run_bidirectional
    from sklearn.decomposition import PCA
    import nibabel as nib

    os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
        + os.path.join(os.path.dirname(__import__('torch').__file__), 'lib') + ';'
        + os.environ.get('PATH', ''))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    DATA_DIR = 'G:/JHU_CA'
    OUT = 'D:/code/JHU_CA/output_early_v2'
    AFFINE = np.eye(4); AFFINE[0,0]=AFFINE[1,1]=0.859; AFFINE[2,2]=1.0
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
    duct = anatomy == 1

    # upstream dir = toward tail (x small) for TCIA (head at high x)
    pan = np.argwhere(sel)
    v = PCA(n_components=3).fit(pan).components_[0]
    head_candidates = pan[pan @ v > np.percentile(pan @ v, 80)]
    seed = head_candidates[len(head_candidates)//2]

    res = run_bidirectional(ct_crop, mask_crop, sel, steps=100, bidirectional=True,
                            seed=42, head_at_low_axis=False, seed_override=seed)
    s = res['state']
    tumor = (s >= 10) & (s < 160)
    upstream_dir = -v  # toward tail (x small)

    ct_dilated, dilated, stat = dilate_upstream_duct(
        ct_crop, duct, tumor, upstream_dir, sel, dilate_iter=2, fluid_hu=5.0)
    print(f"MPD dilation: upstream_duct={stat['upstream_duct']}vox, "
          f"dilated={stat['dilated']}vox (+{stat['dilated']/max(stat['upstream_duct'],1):.1f}x)")
    d = os.path.join(OUT, 'mpd_dilated')
    os.makedirs(d, exist_ok=True)
    nib.save(nib.Nifti1Image(ct_dilated.astype(np.float32), AFFINE), os.path.join(d, 'ct_mpd_dilated.nii.gz'))
    nib.save(nib.Nifti1Image((dilated*1).astype(np.uint8), AFFINE), os.path.join(d, 'dilated_duct.nii.gz'))
    nib.save(nib.Nifti1Image((duct*1).astype(np.uint8), AFFINE), os.path.join(d, 'duct_orig.nii.gz'))
    print(f"输出: {d}/")


if __name__ == '__main__':
    main()
