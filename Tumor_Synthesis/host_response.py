"""Pancreas host-response field for bidirectional tumor-host interaction.

State: A_tau(x) in [0,1] — local pancreatic parenchyma health
  A=1.0: normal tissue, A<1.0: progressive atrophy/response

Loop:
  CA tumor growth → interaction accumulation H_tau
  → response field A_tau update → resistance R_tau update → next CA step
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_dilation


class HostResponseField:
    """Manages the pancreas response field A_tau and its feedback to resistance."""
    
    def __init__(self, shape, pancreas_mask, duct_mask, excluded,
                 update_every=5, decay_rate=0.02,
                 contact_threshold=30, duct_influence_radius=5,
                 head_at_low_axis=True):
        """
        Args:
            shape: (D,H,W)
            pancreas_mask: bool array, 1=pancreas parenchyma
            duct_mask: bool array, 1=duct lumen (excluded region)
            excluded: uint8 array, bit0=duct, bit1=vessel
            update_every: update A/R every N CA steps (contact unit = CA steps)
            decay_rate: how fast A decays per interaction
            contact_threshold: CA steps of sustained contact to trigger response
            duct_influence_radius: how far upstream duct influence reaches (voxels)
        """
        self.pancreas = pancreas_mask.astype(bool)
        self.duct = duct_mask.astype(bool)
        self.excluded = excluded
        self.update_every = update_every
        self.decay_rate = decay_rate
        self.contact_threshold = contact_threshold
        self.duct_radius = duct_influence_radius
        
        self.head_at_low_axis = head_at_low_axis
        # Response field: 1.0 = normal
        self.A = np.ones(shape, dtype=np.float32)
        # Host influence field (accumulated interaction)
        self.H = np.zeros(shape, dtype=np.float32)
        # Sustained contact counter per voxel
        self.contact_duration = np.zeros(shape, dtype=np.int32)
        # Duct upstream influence map (precomputed)
        self._duct_upstream = self._compute_duct_upstream()
        
        self.history = {
            'A_min': [], 'A_mean': [], 'atrophied_voxels': [],
        }
    
    def _compute_duct_upstream(self):
        """Mark tissue upstream of duct lumina (within influence radius).
        Uses distance from duct to define a band around duct, representing
        the parenchyma that would be affected by duct obstruction.
        """
        if not self.duct.any():
            return np.zeros(self.pancreas.shape, dtype=np.float32)
        # Distance to nearest duct lumen
        dist = distance_transform_edt(~self.duct)
        # Influence: Gaussian falloff from duct within radius
        influence = np.exp(-(dist**2) / (2 * (self.duct_radius/3.0)**2))
        influence[dist > self.duct_radius] = 0
        # Only affect pancreas tissue
        influence = influence * self.pancreas
        return influence.astype(np.float32)
    
    def compute_H(self, state, pressure, step):
        """Compute host influence field H_tau from current state.
        
        H = w_duct * H_duct + w_prox * H_prox + w_dur * H_dur
        
        V4 (early-sign focus): H_prox is UPSTREAM-PREFERRED — per the
        literature (Gonda 2024; Miura 2021; Toshima 2021), parenchymal
        atrophy occurs UPSTREAM of the tumor (duct obstruction → upstream
        acinar loss), NOT uniformly around the tumor. So the proximity
        influence is applied along the pancreatic long axis away from the
        tumor (toward the tail), with a longer reach than the old isotropic
        falloff. H_duct (tumor-duct contact) and H_dur (sustained contact)
        are kept for the immediate peritumoral zone.
        """
        tumor = ((state >= 10) & (state < 160))
        
        # --- upstream direction along pancreatic long axis ---
        upstream, udir = self._upstream_mask(tumor)
        
        # --- H_duct: tumor cells near duct → upstream parenchyma response
        tum_dilated = binary_dilation(tumor, iterations=2)
        near_duct = self._duct_upstream > 0.1
        contact_zone = tum_dilated & self.pancreas & ~tumor & near_duct
        H_duct = np.zeros_like(self.A, dtype=np.float32)
        H_duct[contact_zone] = self._duct_upstream[contact_zone]
        
        # --- H_prox: UPSTREAM Gaussian falloff along the long axis ---
        # distance along upstream axis from tumor plane; reach ~18 vox (~15mm)
        coords = np.argwhere(self.pancreas)
        c_tum = np.argwhere(tumor).mean(0) if tumor.any() else np.array(self.pancreas.shape)/2
        proj = (coords - c_tum) @ udir
        H_prox = np.zeros_like(self.A, dtype=np.float32)
        up_reach = 18.0  # voxels upstream reach (atrophy covers large upstream area)
        sigma_up = 5.0
        vals = np.where(proj > 0,
                        np.exp(-(np.minimum(proj, up_reach*3)**2) / (2 * sigma_up**2)),
                        0.0)  # only UPSTREAM (proj>0) gets influence
        H_prox[coords[:,0], coords[:,1], coords[:,2]] = vals * self.pancreas[coords[:,0], coords[:,1], coords[:,2]]
        # decay with transverse distance from the axis too (stay focal)
        dtt = distance_transform_edt(~tumor)
        H_prox *= np.exp(-(dtt**2) / (2 * 8.0**2))
        H_prox[~self.pancreas] = 0
        H_prox[tumor] = 0
        
        # --- H_duration: sustained contact (unit = CA steps, I5 fix)
        # Inside tumor: reset to 0
        self.contact_duration[tumor] = 0
        # Nearby pancreas (contact zone): accumulate by update_every CA steps
        new_contact = tum_dilated & self.pancreas & ~tumor
        self.contact_duration[new_contact] = np.minimum(
            self.contact_duration[new_contact] + self.update_every,
            self.contact_threshold)
        # I10 fix: regions no longer in contact decay back (tumor moved away)
        non_contact = self.pancreas & ~tumor & ~new_contact
        self.contact_duration[non_contact] = np.maximum(
            self.contact_duration[non_contact] - self.update_every, 0)
        H_dur = np.clip(self.contact_duration / self.contact_threshold, 0, 1).astype(np.float32)
        
        # Combine (upstream prox is the dominant early-sign contributor)
        self.H = (0.2 * H_duct + 0.65 * H_prox + 0.15 * H_dur)
        
        # Record history
        self.history['A_mean'].append(float(self.A.mean()))
        self.history['A_min'].append(float(self.A.min()))
        self.history['atrophied_voxels'].append(int((self.A < 0.8).sum()))
        
        return self.H
    
    def _upstream_mask(self, tumor):
        """Pancreatic long axis (PCA) and the UPSTREAM direction.
        
        Upstream = the END OF THE GLAND OPPOSITE THE HEAD (toward the tail),
        where duct-obstruction atrophy appears first (Gonda 2024). The head is
        at the low or high PCA-axis end depending on `head_at_low_axis`:
          - head_at_low_axis=True  : head at low end  → upstream = +v (high end)
          - head_at_low_axis=False : head at high end → upstream = -v (low end)
        NOTE: for TCIA (PANCREAS_0001) the head is at the HIGH x end, so
        head_at_low_axis must be False for this dataset (run_interaction_v2
        passes it through from its own parameter).
        """
        from sklearn.decomposition import PCA as _PCA
        pan_coords = np.argwhere(self.pancreas)
        if len(pan_coords) < 10:
            return self.pancreas.copy(), np.array([0.0, 0.0, 1.0])
        v = _PCA(n_components=3).fit(pan_coords).components_[0]
        # v points toward the HIGH axis end. Upstream is opposite the head.
        udir = v if self.head_at_low_axis else -v
        return self.pancreas.copy(), udir
    
    def update_A(self):
        """Decay A based on accumulated influence H."""
        # Only decay pancreas tissue (not outside organ)
        decay = self.decay_rate * self.H * self.pancreas
        self.A = np.clip(self.A - decay, 0.0, 1.0)
        return self.A
    
    def apply_to_resistance(self, R):
        """Feedback: atrophied tissue → lower resistance (easier to replace)."""
        # Atrophy reduces resistance (tissue thinning)
        atrophied = (self.A < 0.9) & self.pancreas
        factor = 0.6 + 0.4 * (self.A[atrophied] / 0.9)
        R = R.copy()
        R[atrophied] = R[atrophied] * factor
        return R
    
    def get_visualization(self):
        """Return A field for visualization (masked to pancreas)."""
        A_vis = self.A.copy()
        A_vis[~self.pancreas] = 1.0  # outside pancreas = neutral
        return A_vis
