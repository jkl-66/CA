"""Dataset loader for world model training"""
import os, json, glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class TumorDataset(Dataset):
    def __init__(self, data_dir, split='train', val_ratio=0.15):
        self.files = sorted(glob.glob(os.path.join(data_dir, "sample_*.npz")))
        with open(os.path.join(data_dir, "metadata.json")) as f:
            self.meta = json.load(f)
        
        n = len(self.files)
        n_val = int(n * val_ratio)
        indices = list(range(n))
        split_idx = indices[:n-n_val] if split == 'train' else indices[n-n_val:]
        self.files = [self.files[i] for i in split_idx]
        self.meta = [self.meta[i] for i in split_idx]
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        # ct: (D, H, W), normalize to [0,1]
        ct = data['ct_synth'].astype(np.float32)
        ct = np.clip((ct + 200) / 500, 0, 1)  # HU [-200,300] -> [0,1]
        ct_healthy = data['ct_healthy'].astype(np.float32)
        ct_healthy = np.clip((ct_healthy + 200) / 500, 0, 1)
        mask = (data['mask'] > 1).astype(np.float32)
        
        # Condition vector
        cond = np.array([
            data['patient_age'] / 100.0,
            data['patient_sex'],
            data['patient_smoker'],
            data['patient_bmi'] / 40.0,
            data['patient_diabetes'],
            data['steps'] / 200.0,
        ], dtype=np.float32)
        
        return {
            'ct': ct[None],        # (1, D, H, W)
            'ct_healthy': ct_healthy[None],
            'mask': mask[None],
            'cond': cond,
            'name': os.path.basename(self.files[idx]),
        }


def get_dataloader(data_dir, batch_size=4, split='train'):
    ds = TumorDataset(data_dir, split=split)
    return DataLoader(ds, batch_size=batch_size, shuffle=(split=='train'),
                      num_workers=0, pin_memory=True), ds
