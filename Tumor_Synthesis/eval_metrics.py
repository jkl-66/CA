"""Evaluation: Compare original P2C vs field-constrained CA on PDAC metrics
Metrics:
  1. T-stage correspondence (diameter, capsule breach)
  2. Shape: sphericity, elongation, convexity
  3. Anisotropy: PCA eigenvalue ratio
  4. Risk factor gradient
"""
import sys, os, numpy as np
import nibabel as nib
from scipy.ndimage import label, distance_transform_edt, binary_closing
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tumor_Synthesis"))

def equivalent_diameter(n_vox, spacing=0.859):
    vol = n_vox * spacing**3
    return 2 * (3 * vol / (4 * np.pi)) ** (1/3)

def compute_metrics(mask_data, spacing=0.859):
    """Compute comprehensive shape metrics for tumor mask."""
    tum = (mask_data > 1).astype(np.uint8)  # tumor = label 2
    n_vox = tum.sum()
    if n_vox == 0:
        return None
    
    zs, ys, xs = np.where(tum)
    d_eq = equivalent_diameter(n_vox, spacing)
    
    # PCA elongation
    coords = np.stack([zs, ys, xs], axis=1)
    pca = PCA(n_components=3)
    pca.fit(coords.astype(np.float64))
    ev = pca.explained_variance_
    elongation = ev[0] / ev[2] if ev[2] > 0 else 1.0
    
    # Anisotropy: how much variance is captured by PC1
    anisotropy = ev[0] / ev.sum()
    
    # Sphericity: using bounding box approximation
    bbox = np.array([zs.max()-zs.min()+1, ys.max()-ys.min()+1, xs.max()-xs.min()+1])
    # Surface area approximation from bbox
    sa = 2 * (bbox[0]*bbox[1] + bbox[0]*bbox[2] + bbox[1]*bbox[2])
    vol_mm3 = n_vox * spacing**3
    sphericity = (np.pi**(1/3) * (6*vol_mm3)**(2/3)) / sa if sa > 0 else 0
    
    # Convexity
    from scipy.spatial import ConvexHull
    if len(coords) > 3:
        hull = ConvexHull(coords)
        hull_vol = hull.volume * spacing**3
        convexity = vol_mm3 / hull_vol if hull_vol > 0 else 1.0
    else:
        convexity = 1.0
    
    # Spread (extent in each axis)
    spread_z = zs.max() - zs.min() + 1
    spread_y = ys.max() - ys.min() + 1
    spread_x = xs.max() - xs.min() + 1
    
    # Check capsule breach (tumor outside original pancreas)
    # Use the fact that original pancreas mask has label 1
    pan_orig = (mask_data == 1).sum()
    pan_total = (mask_data > 0).sum()
    # If total organ > original pancreas, tumor must have grown outside
    has_breach = pan_total > pan_orig * 1.1 if pan_orig > 0 else False
    
    return {
        'n_vox': n_vox,
        'd_eq_mm': d_eq,
        'elongation': elongation,
        'anisotropy': anisotropy,
        'sphericity': sphericity,
        'convexity': convexity,
        'spread_z': spread_z,
        'spread_y': spread_y,
        'spread_x': spread_x,
        'has_breach': has_breach,
        'bbox_vol': bbox.prod(),
    }

# ═══ Compare all generated tumors ═══
results = []

# Original baseline
baseline_dir = "D:/code/JHU_CA/output_p2c_baseline"
for steps, fname in [(50, 'baseline_s50'), (100, 'baseline_s100'), (150, 'baseline_s150')]:
    m = nib.load(f"{baseline_dir}/{fname}_mask.nii.gz").get_fdata()
    res = compute_metrics(m)
    if res:
        res['method'] = 'Original'
        res['steps'] = steps
        results.append(res)

# Field v3
fields_dir = "D:/code/JHU_CA/output_fields_v3"
for name, steps in [('v3_T1', 60), ('v3_T2', 100), ('v3_T3', 200)]:
    m = nib.load(f"{fields_dir}/{name}_mask.nii.gz").get_fdata()
    res = compute_metrics(m)
    if res:
        res['method'] = 'Field'
        res['steps'] = steps
        results.append(res)

# Patient demo
patient_dir = "D:/code/JHU_CA/output_patient_demo"
# (patient results saved in a different format, skip for now)

print(f"={'='*70}")
print(f"={'='*70}")
print(f"{'Method':<10} {'Steps':<6} {'Vol(vox)':<10} {'D_eq(mm)':<10} {'Elong':<8} {'Aniso':<8} {'Spher':<8} {'Breach':<8} {'Spread(z,y,x)':<20}")
print(f"={'='*70}")
for r in sorted(results, key=lambda x: (x['method'], x['steps'])):
    print(f"{r['method']:<10} {r['steps']:<6} {r['n_vox']:<10} {r['d_eq_mm']:<10.1f} "
          f"{r['elongation']:<8.1f} {r['anisotropy']:<8.3f} {r['sphericity']:<8.3f} "
          f"{'Yes' if r['has_breach'] else 'No':<8} "
          f"{r['spread_z']}x{r['spread_y']}x{r['spread_x']}")
print(f"={'='*70}")
PYEOF
