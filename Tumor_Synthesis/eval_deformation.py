"""几何形变评估：机制性近似形变原型（默认 enable=False，不破坏现有结果）。

核心问题：当前 V2 的 A 场是"萎缩/CT 响应强度"，不是真实几何位移。
本脚本实现最小机制性形变：
  1. 位移场 U(x) = w_mass * U_mass(x) + w_atr * U_atr(x)
     - U_mass: 肿瘤膨胀推挤（pressure 场 / tumor distance 梯度）
     - U_atr: 萎缩收缩（A<1 区域向内收缩）
  2. scipy map_coordinates 重采样 CT 与 pancreas mask
  3. 输出 deformation_field.nii.gz + 变形前后 mask/体积/表面积/质心/Jacobian

定位声明：这是"机制性近似形变"，非真实患者纵向配准结果。
"""
import os, sys
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt, map_coordinates, gaussian_filter

os.environ['PATH'] = (r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;'
    + os.path.join(os.path.dirname(__import__('torch').__file__), 'lib') + ';'
    + os.environ.get('PATH', ''))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "."))
import run_interaction_v2 as R
from run_interaction_v2 import run_bidirectional

DATA_DIR = 'G:/JHU_CA'
OUT = 'D:/code/JHU_CA/output_nifti/deformation'
os.makedirs(OUT, exist_ok=True)
AFFINE = np.eye(4); AFFINE[0,0]=AFFINE[1,1]=0.859; AFFINE[2,2]=1.0

def surface_area(mask, spacing=(0.859,0.859,1.0)):
    """近似表面积：边界体素数 × 平均面元（Marching-cube 近似）。"""
    from scipy.ndimage import binary_erosion
    surf = mask & ~binary_erosion(mask)
    return int(surf.sum())

def centroid(mask):
    zyx = np.argwhere(mask)
    return zyx.mean(0) if len(zyx) else np.array([0,0,0])

def apply_deformation(vol, U, order=1):
    """U: (D,H,W,3) 位移场（voxel 单位，正值=沿坐标正方向位移）。
    返回变形后的 volume（map_coordinates 前向映射）。
    """
    shape = vol.shape
    grid = np.meshgrid(*[np.arange(s) for s in shape], indexing='ij')
    coords = [grid[d] + U[..., d] for d in range(3)]
    return map_coordinates(vol, coords, order=order, mode='nearest', cval=0)

def jacobian_det(U, spacing=(0.859,0.859,1.0)):
    """位移场 Jacobian 行列式（近似）：J = I + grad(U)，检测折叠/翻转。"""
    J = np.zeros(U.shape + (3,), dtype=np.float32)
    for i in range(3):
        J[..., i, 0] = np.gradient(U[..., i], spacing[0], axis=0)  # dz
        J[..., i, 1] = np.gradient(U[..., i], spacing[1], axis=1)  # dy
        J[..., i, 2] = np.gradient(U[..., i], spacing[2], axis=2)  # dx
    J = J + np.eye(3)[None, None, None]  # I + grad
    det = (J[...,0,0]*(J[...,1,1]*J[...,2,2]-J[...,1,2]*J[...,2,1])
         - J[...,0,1]*(J[...,1,0]*J[...,2,2]-J[...,1,2]*J[...,2,0])
         + J[...,0,2]*(J[...,1,0]*J[...,2,1]-J[...,1,1]*J[...,2,0]))
    return det

def build_deformation_and_apply(ct_region, tumor, A, pancreas_mask, upstream_dir,
                                mass_w=0.8, atr_w=0.5, max_disp=2.5):
    """构建机制性位移场并应用（可选几何形变层）。
    U = mass_w·U_mass(肿瘤膨胀推挤) + atr_w·U_atr(萎缩收缩)
    返回 (变形后CT, deformation dict)。
    默认关闭（enable_deformation=False），不破坏现有结果。
    """
    from scipy.ndimage import distance_transform_edt as dte, gaussian_filter
    d_tumor = dte(~tumor)
    grad = np.gradient(d_tumor, 0.859, 0.859, 1.0, edge_order=1)
    gnorm = np.sqrt(sum(g**2 for g in grad)) + 1e-6
    U_mass = np.stack([g/gnorm for g in grad], axis=-1)
    amp = np.clip((8 - d_tumor) / 8, 0, 1) * np.exp(-((d_tumor-4)/3)**2)
    amp = amp * (pancreas_mask & ~tumor) * max_disp
    U_mass = U_mass * amp[..., None]
    # 萎缩收缩
    atr = (A < 0.95) & pancreas_mask & (tumor == 0)
    d_pan = dte(~pancreas_mask)
    sdf = d_pan * pancreas_mask - dte(pancreas_mask) * (~pancreas_mask)
    gs = np.gradient(sdf, 0.859, 0.859, 1.0, edge_order=1)
    gsn = np.sqrt(sum(g**2 for g in gs)) + 1e-6
    U_atr = np.stack([g/gsn for g in gs], axis=-1)
    amp_atr = np.clip(1 - A, 0, 0.4)[..., None] * atr[..., None] * 1.5
    U_atr = U_atr * amp_atr
    U = mass_w * U_mass + atr_w * U_atr
    U_s = np.stack([gaussian_filter(U[..., i], sigma=1.2) for i in range(3)], axis=-1)
    U_s[~pancreas_mask] = 0
    ct_warped = apply_deformation(ct_region, U_s)
    jdet = jacobian_det(U_s)
    return ct_warped, dict(displacement_max=float(np.abs(U_s).max()),
                           jacobian_min=float(jdet.min()),
                           jacobian_max=float(jdet.max()),
                           fold_frac=float((jdet <= 0).mean()))


def main(enable=False):
    # ── 数据 ──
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

    # ── 运行 V2（全开）──
    R.BASE_PARAMS['death_steps'] = 8
    res = run_bidirectional(ct_crop, mask_crop, sel, steps=200, bidirectional=True,
                            seed=42)
    state = res['state']
    tumor = (state >= 10) & (state < 160)
    host = res['host']
    A = host.A if host else np.ones(ct_crop.shape, np.float32)

    print(f"tumor={tumor.sum()}, pancreas={sel.sum()}, A_min={A.min():.3f}")

    if not enable:
        print("\n[deformation DISABLED] 默认关闭——几何形变是机制性近似，"
              "未经验证前不写入生成结果。")
        print("启用方法: eval_deformation.py main(enable=True)")
        # 只输出位移场预览（不应用）
        return

    # ── 位移场构建 ──
    # U_mass: 肿瘤膨胀推挤 —— 从肿瘤边界向外推（对胰腺实质）
    d_tumor = distance_transform_edt(~tumor)
    # 位移方向：沿远离肿瘤的方向（梯度），幅度随距离衰减
    grad = np.gradient(d_tumor, 0.859, 0.859, 1.0, edge_order=1)
    gnorm = np.sqrt(sum(g**2 for g in grad)) + 1e-6
    U_mass = np.stack([g/gnorm for g in grad], axis=-1)  # 方向
    # 幅度：在肿瘤外围 2-8 vox 内推挤，峰值 ~2.5 vox
    amp = np.clip((8 - d_tumor) / 8, 0, 1) * np.exp(-((d_tumor-4)/3)**2)
    amp = amp * (sel & ~tumor) * 2.5
    U_mass = U_mass * amp[..., None]

    # U_atr: 萎缩收缩 —— A<1 区域向胰腺内部收缩
    atr = (A < 0.95) & sel & ~tumor
    # 胰腺 SDF：负=内部
    d_pan = distance_transform_edt(~sel)
    sdf = d_pan * (sel.astype(float)) - distance_transform_edt(sel) * (~sel)
    # 向内方向 = SDF 负梯度（指向胰腺内部）
    gs = np.gradient(sdf, 0.859, 0.859, 1.0, edge_order=1)
    gsn = np.sqrt(sum(g**2 for g in gs)) + 1e-6
    U_atr = np.stack([g/gsn for g in gs], axis=-1)
    amp_atr = np.clip(1 - A, 0, 0.4)[..., None] * atr[..., None] * 1.5
    U_atr = U_atr * amp_atr

    U = 0.8 * U_mass + 0.5 * U_atr
    # 平滑
    U_s = np.stack([gaussian_filter(U[..., i], sigma=1.2) for i in range(3)], axis=-1)
    U_s[~sel] = 0  # 只变形胰腺

    # ── 应用 ──
    ct_warped = apply_deformation(ct_crop, U_s)
    mask_warped = apply_deformation(sel.astype(np.float32), U_s) > 0.5

    # ── 检查 ──
    jdet = jacobian_det(U_s)
    print(f"\n=== 几何形变检查 ===")
    print(f"位移幅度: max={np.abs(U_s).max():.2f} vox, mean={np.abs(U_s).mean():.4f}")
    print(f"Jacobian det: min={jdet.min():.3f}, max={jdet.max():.3f}, "
          f"fold_frac={(jdet<=0).mean()*100:.3f}%")
    vol_before = sel.sum() * 0.859**3
    vol_after = mask_warped.sum() * 0.859**3
    sa_before = surface_area(sel); sa_after = surface_area(mask_warped)
    c_before = centroid(sel); c_after = centroid(mask_warped)
    print(f"胰腺体积: {vol_before:.0f} -> {vol_after:.0f} mm^3 ({(vol_after/vol_before-1)*100:+.1f}%)")
    print(f"表面积: {sa_before} -> {sa_after}")
    print(f"质心位移: {np.linalg.norm(c_after-c_before):.2f} vox")

    # ── 保存 ──
    nib.save(nib.Nifti1Image(U_s.astype(np.float32), AFFINE), os.path.join(OUT, 'deformation_field.nii.gz'))
    nib.save(nib.Nifti1Image(ct_warped.astype(np.float32), AFFINE), os.path.join(OUT, 'ct_warped.nii.gz'))
    nib.save(nib.Nifti1Image((mask_warped*1).astype(np.uint8), AFFINE), os.path.join(OUT, 'pancreas_warped.nii.gz'))
    nib.save(nib.Nifti1Image(jdet.astype(np.float32), AFFINE), os.path.join(OUT, 'jacobian_det.nii.gz'))
    print(f"\n输出: {OUT}/")

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--enable', action='store_true')
    args = ap.parse_args()
    main(enable=args.enable)
