"""End-to-end pipeline: condition fields + local diffusion training.

Loads real tumor data, builds condition fields, trains local diffusion.
"""
import os, sys, random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.dirname(__file__))
from condition_fields import compute_fields, apply_warp, get_repair_region, prepare_condition_channels
from local_diffusion import LocalDiffusion

DATA_DIR = "G:/JHU_CA/Task07_Pancreas/Task07_Pancreas"
CKPT_DIR = "D:/code/JHU_CA/data/world_model_checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")


class TumorCropDataset(Dataset):
    """Load real tumor cases, crop around tumor, build condition fields."""
    def __init__(self, data_dir, max_cases=100, crop_size=(64,64,64)):
        imgs = sorted([f for f in os.listdir(os.path.join(data_dir, "imagesTr"))
                       if f.endswith('.nii.gz') and not f.startswith('.')])
        self.files = imgs[:max_cases]
        self.data_dir = data_dir
        self.crop_size = crop_size
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        f = self.files[idx]
        ct = nib.load(os.path.join(self.data_dir, "imagesTr", f))
        lbl = nib.load(os.path.join(self.data_dir, "labelsTr", f))
        ct_d = ct.get_fdata().astype(np.float32)
        lbl_d = lbl.get_fdata()
        
        tum_mask = (lbl_d == 2).astype(np.uint8)
        pan_mask = (lbl_d == 1).astype(np.uint8)
        
        if tum_mask.sum() < 100:
            # Fallback: return zeros if no tumor
            return self.__getitem__((idx + 1) % len(self.files))
        
        # Crop to tumor region + margin
        zs, ys, xs = np.where(tum_mask)
        margin = 20
        z0 = max(zs.min() - margin, 0)
        z1 = min(zs.max() + margin, ct_d.shape[0])
        y0 = max(ys.min() - margin, 0)
        y1 = min(ys.max() + margin, ct_d.shape[1])
        x0 = max(xs.min() - margin, 0)
        x1 = min(xs.max() + margin, ct_d.shape[2])
        
        ct_crop = ct_d[z0:z1, y0:y1, x0:x1]
        tum_crop = tum_mask[z0:z1, y0:y1, x0:x1]
        pan_crop = pan_mask[z0:z1, y0:y1, x0:x1]
        
        # Resize to fixed crop_size
        from scipy.ndimage import zoom
        factors = (self.crop_size[0]/ct_crop.shape[0],
                   self.crop_size[1]/ct_crop.shape[1],
                   self.crop_size[2]/ct_crop.shape[2])
        ct_crop = zoom(ct_crop, factors, order=1)
        tum_crop = (zoom(tum_crop.astype(float), factors, order=0) > 0.5).astype(np.uint8)
        pan_crop = (zoom(pan_crop.astype(float), factors, order=0) > 0.5).astype(np.uint8)
        
        # Compute ΔHU from original (not cropped/resized)
        hu_tumor = ct_d[tum_mask > 0].mean() if tum_mask.sum() > 0 else 0
        hu_pancreas = ct_d[pan_mask > 0].mean() if pan_mask.sum() > 0 else 0
        delta_hu = float(hu_tumor - hu_pancreas)
        
        # Compute fields
        fields = compute_fields(tum_crop, pan_crop, alpha=0.3)
        cond, R = prepare_condition_channels(ct_crop, fields, delta_hu)
        
        # Normalize CT
        ct_norm = np.clip((ct_crop + 200) / 500, 0, 1).astype(np.float32)
        
        return {
            'ct': ct_norm[None],       # (1,D,H,W)
            'cond': cond.astype(np.float32),  # (6,D,H,W)
            'R': R[None],               # (1,D,H,W)
            'delta_hu': delta_hu,
            'name': f,
        }


# Data
ds = TumorCropDataset(DATA_DIR, max_cases=50)
dl = DataLoader(ds, batch_size=1, shuffle=True, num_workers=0)
print(f"Dataset: {len(ds)} cases")

# Model
model = LocalDiffusion(in_ch=7, base_ch=32, timesteps=50).to(device)  # 6 cond + 1 noisy CT
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)

# Training
n_epochs = 50
print(f"\nTraining Local Diffusion for {n_epochs} epochs...")
for epoch in range(n_epochs):
    total_loss = 0
    for batch in dl:
        x0 = batch['ct'].to(device)
        cond = batch['cond'].to(device)
        R = batch['R'].to(device)
        
        loss, dl_loss, id_loss = model(x0, cond, R)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    
    avg = total_loss / len(dl)
    if (epoch+1) % 10 == 0 or epoch == 0:
        print(f"  Epoch {epoch+1}/{n_epochs}: loss={avg:.6f}")

torch.save(model.state_dict(), os.path.join(CKPT_DIR, "local_diffusion.pth"))
print(f"\nModel saved to {CKPT_DIR}/local_diffusion.pth")
