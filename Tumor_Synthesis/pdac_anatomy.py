"""PDAC-anatomy-specific functions: seed placement + differentiated resistance field.

Literature basis:
  - PDAC location distribution: head 60-70%, body 15-20%, tail 10-15%
    (ACS; NCCN Guidelines; AJCC staging)
  - Head is dense glandular tissue surrounded by duodenum/portal vein/SMA/SMV/CBD,
    surgery highest difficulty (pancreaticoduodenectomy)
  - Tail has more fat infiltration, less dense parenchyma
  - PDAC originates from ductal epithelium and spreads longitudinally along ducts
    (pagetoid spread / cancerization of ducts); duct wall band is a low-resistance
    growth corridor, but the duct LUMEN remains excluded
"""
import numpy as np
from sklearn.decomposition import PCA
from scipy.ndimage import distance_transform_edt, binary_dilation


def _pancreas_axis_coord(pancreas_mask):
    """Map each pancreas voxel to its normalized position [0,1] along the organ's
    principal (long) axis via PCA. 0 = one end, 1 = other end."""
    coords = np.argwhere(pancreas_mask)
    if len(coords) < 10:
        return np.zeros(pancreas_mask.shape, dtype=np.float32)
    pca = PCA(n_components=3).fit(coords.astype(np.float64))
    axis = pca.components_[0]  # principal direction
    # Project all pancreas voxels onto axis
    proj = coords @ axis
    pmin, pmax = proj.min(), proj.max()
    norm = (proj - pmin) / max(pmax - pmin, 1e-6)  # [0,1] along long axis
    coord_map = np.zeros(pancreas_mask.shape, dtype=np.float32)
    coord_map[tuple(coords.T)] = norm
    return coord_map


def sample_pdac_seed(pancreas_mask, duct_mask, rng=None,
                     head_prob=0.60, body_prob=0.25, duct_bias=0.6,
                     head_at_low_axis=True, seed_override=None):
    """Sample a tumor seed position following PDAC epidemiology.
    
    Locations along the pancreatic long axis (PCA principal axis):
      head (0-33%): 60% probability
      body (33-66%): 25%
      tail (66-100%): 15%
    `head_at_low_axis` controls which end of the PCA axis is the head.
    Anatomy basis: head abuts the duodenum/portal vein/SMA (right side,
    medial); tail points toward the splenic hilum (left, lateral). If the
    dataset's orientation is known, set `head_at_low_axis` accordingly.
    Additionally, with `duct_bias` probability prefer a seed near duct tissue
    (PDAC ductal origin), falling back to the region-appropriate position.
    If `seed_override=(z,y,x)` is given, return it verbatim (manual placement).
    
    Returns: (z, y, x) voxel coordinate within pancreas_mask.
    """
    if seed_override is not None:
        return tuple(int(v) for v in seed_override)
    if rng is None:
        rng = np.random.default_rng()
    coord = _pancreas_axis_coord(pancreas_mask)
    pancreas_coords = np.argwhere(pancreas_mask)

    # Region assignment along long axis (head/tail end depends on orientation)
    axis_vals = coord[pancreas_coords[:, 0], pancreas_coords[:, 1], pancreas_coords[:, 2]]
    if not head_at_low_axis:
        axis_vals = 1.0 - axis_vals  # flip: high end is now the head

    # Weighted region selection
    region = rng.choice([0, 1, 2], p=[head_prob, body_prob, 1 - head_prob - body_prob])
    if region == 0:      # head: low end of long axis
        in_region = axis_vals < 0.33
    elif region == 1:    # body: middle
        in_region = (axis_vals >= 0.33) & (axis_vals < 0.66)
    else:                # tail: high end
        in_region = axis_vals >= 0.66
    region_coords = pancreas_coords[in_region]
    if len(region_coords) == 0:
        region_coords = pancreas_coords  # fallback: whole pancreas

    # Duct bias: try to seed near duct within the region
    if duct_mask.any() and rng.random() < duct_bias:
        # Duct voxels inside the chosen region
        duct_region = duct_mask.copy()
        # Only keep duct voxels whose coordinate is in region (approx via dilation)
        dcoords = np.argwhere(duct_mask)
        if len(dcoords):
            d_axis = coord[dcoords[:, 0], dcoords[:, 1], dcoords[:, 2]]
            if region == 0:
                d_ok = d_axis < 0.4
            elif region == 1:
                d_ok = (d_axis >= 0.25) & (d_axis < 0.75)
            else:
                d_ok = d_axis >= 0.6
            if d_ok.any():
                chosen = dcoords[d_ok][rng.integers(d_ok.sum())]
                return tuple(chosen)

    # Fallback: random voxel within region (near duct if possible via dilation)
    dilated_duct = binary_dilation(duct_mask, iterations=3) if duct_mask.any() else None
    if dilated_duct is not None:
        near_duct = dilated_duct & pancreas_mask
        # Keep only near-duct voxels inside region
        if rng.random() < duct_bias:
            nd_coords = np.argwhere(near_duct)
            if len(nd_coords):
                nd_axis = coord[nd_coords[:, 0], nd_coords[:, 1], nd_coords[:, 2]]
                mask_ok = (nd_axis >= 0) if region == 0 else (nd_axis >= 0)
                ok = nd_coords[nd_axis < 0.4] if region == 0 else \
                     (nd_coords[(nd_axis >= 0.25) & (nd_axis < 0.75)] if region == 1
                      else nd_coords[nd_axis >= 0.6])
                if len(ok):
                    return tuple(ok[rng.integers(len(ok))])

    chosen = region_coords[rng.integers(len(region_coords))]
    return tuple(chosen)


def build_pdac_resistance(ct, pancreas_mask, duct_mask, vessel_mask):
    """Build image-derived invasion-resistance proxy field (V2, per GPT review).

    Removed (not medically justified as fixed priors):
      - duct wall low-resistance corridor (was 0.20) — duct is ONLY a lumen
        hard-exclusion + interface event, never an attractor
      - head/tail fixed ±0.10 offset — regional differences are already
        reflected in the HU/gradient themselves
      - vessel wall fixed 0.8 — vessel is lumen hard-exclusion; surrounding
        tissue keeps normal resistance

    Resistance construction (patient-relative normalization):
      z_HU(x) = clip((X(x) - median(X_P)) / (IQR(X_P)+eps), -3, 3)
      g(x)    = |∇X(x)| / (Q95(|∇X|_P) + eps)
      R_img(x)= sigma(a·z_HU + b·g + c)      [inside pancreas]
      R_ext(d) = r0 + r1·d_outside           [linear outside penalty]

    NOTE: this is an image-derived proxy, NOT tissue stiffness. The (a,b,c)
    are simulation parameters, not calibrated medical constants.
    """
    from scipy.ndimage import distance_transform_edt, sobel
    X = ct.astype(np.float32)

    # ---- inside-pancreas: patient-relative HU + gradient ----
    pan_vals = X[pancreas_mask]
    med = np.median(pan_vals)
    q25, q75 = np.percentile(pan_vals, [25, 75])
    iqr = max(q75 - q25, 1e-6)
    z_hu = np.clip((X - med) / iqr, -3.0, 3.0)

    grad = np.sqrt(sobel(X, axis=0)**2 + sobel(X, axis=1)**2 + sobel(X, axis=2)**2)
    g_95 = np.percentile(grad[pancreas_mask], 95) + 1e-6
    g = grad / g_95

    a, b, c = 0.8, 0.5, 0.0  # simulation params (NOT calibrated stiffness)
    def _sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
    R_img = _sigmoid(a * z_hu + b * g + c).astype(np.float32)  # (0,1)
    # normalize inside-pancreas to [0.1, 0.9] so outside penalty dominates
    R_img = 0.1 + 0.8 * (R_img - R_img.min()) / (R_img.max() - R_img.min() + 1e-6)
    R_img[~pancreas_mask] = 0.0  # filled below

    # ---- outside: linear penalty by distance from capsule ----
    outside = ~pancreas_mask
    if outside.any():
        dist_out = distance_transform_edt(outside.astype(np.uint8))  # outward distance
        r0, r1 = 1.6, 0.10
        R_ext = r0 + r1 * dist_out
        R_img[outside] = np.clip(R_ext[outside], 0.1, 2.5)

    # ---- excluded bitmask ----
    # bit0=duct lumen, bit1=vessel lumen (hard exclusion, p_inv=0)
    excluded = np.zeros(ct.shape, dtype=np.uint8)
    excluded[duct_mask & pancreas_mask] |= 0x01
    excluded[vessel_mask & pancreas_mask] |= 0x02
    # bit2 (0x04): extra-pancreatic — pressure not accumulated at the interface
    excluded[outside] |= 0x04
    # bit3 (0x08): extra-pancreatic hard constraint (default ON: tumor stays in
    # gland and grows WITH pancreas shape; breakthrough is a separate option)
    excluded[outside] |= 0x08

    return R_img, excluded


def build_boundary_field(pancreas_mask, sigma_P=2.0):
    """Pancreatic-boundary interaction field B_P (V2, per GPT review).

    B_P(x) = exp(-d_∂P(x)^2 / (2·sigma_P^2))   [peak at boundary, 0 inside core]
    - Not a uniform-thickness "capsule barrier"
    - Used in invasion score as -w_B·B_P(y): boundary interface pressure
    - Outside handled by R_ext linear penalty (not called "T3 breakthrough")
    """
    from scipy.ndimage import distance_transform_edt
    # signed distance: >0 inside pancreas, <0 outside
    inside = distance_transform_edt(pancreas_mask.astype(np.uint8))
    outside = distance_transform_edt((~pancreas_mask).astype(np.uint8))
    sdf = inside - outside
    B_P = np.exp(-(sdf**2) / (2 * sigma_P**2)).astype(np.float32)
    return B_P, sdf
