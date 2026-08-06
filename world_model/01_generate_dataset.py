"""World Model Step 1: Batch generate multi-timepoint CA dataset
Each run saves intermediate states → creates training pairs for dynamics model
"""
import sys, os, random, json
import numpy as np
import torch
import SimpleITK as sitk

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tumor_Synthesis"))
from run_fields_v3 import generate, Args, PARAMS

DATA_DIR = "G:/JHU_CA"
OUT_DIR  = "D:/code/JHU_CA/data/world_model_dataset"
os.makedirs(OUT_DIR, exist_ok=True)

# Load data once
ct = sitk.ReadImage(f"{DATA_DIR}/nifti/PANCREAS_0001.nii.gz")
lbl = sitk.ReadImage(f"{DATA_DIR}/labels/TCIA_pancreas_labels-02-05-2017/label0001.nii.gz")
img = sitk.GetArrayFromImage(ct).astype(np.float32)
mask = sitk.GetArrayFromImage(lbl).astype(np.int32)
if mask.shape[0] > img.shape[0]: mask = mask[:img.shape[0]]

args = Args(gpu=0)

# Crop pancreas region
organ_region = np.where(mask > 0)
min_z, max_z = int(np.min(organ_region[0])), int(np.max(organ_region[0]))
min_y, max_y = int(np.min(organ_region[1])), int(np.max(organ_region[1]))
min_x, max_x = int(np.min(organ_region[2])), int(np.max(organ_region[2]))
crop_z, crop_y, crop_x = (min_z, max_z+1), (min_y, max_y+1), (min_x, max_x+1)
print(f"Pancreas crop: z=[{min_z},{max_z}] y=[{min_y},{max_y}] x=[{min_x},{max_x}]")

# Generate dataset: vary seeds, steps, patient profiles
n_samples = 24
save_interval = 10  # save every N steps

# We'll patch generate() to save intermediate states
# For now, use the existing generate() at multiple step sizes

metadata = []
for i in range(n_samples):
    seed = 100 + i
    steps = 40 + (i % 5) * 20  # 40, 60, 80, 100, 120 cycling
    
    # Vary patient profiles across samples
    profiles = [
        {'age':45,'sex':'F','smoker':False,'bmi':22,'diabetes':False},
        {'age':60,'sex':'M','smoker':True,'bmi':27,'diabetes':False},
        {'age':70,'sex':'M','smoker':False,'bmi':24,'diabetes':False},
        {'age':75,'sex':'M','smoker':True,'bmi':32,'diabetes':True},
    ]
    pinfo = profiles[i % len(profiles)]
    
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    
    name = f"sample_{i:03d}"
    print(f"\n[{i+1}/{n_samples}] {name}: steps={steps}, seed={seed}, prof={pinfo['age']}/{pinfo['sex']}")
    
    try:
        img_out, mask_out, n_raw, n_final, elapsed = generate(
            img.copy(), mask.copy(), steps, args, patient_info=pinfo)
        
        # Crop to pancreas region to save disk space
        ct_crop = img_out[min_z:max_z+1, min_y:max_y+1, min_x:max_x+1]
        mask_crop = mask_out[min_z:max_z+1, min_y:max_y+1, min_x:max_x+1]
        healthy_crop = img[min_z:max_z+1, min_y:max_y+1, min_x:max_x+1]
        
        # Save
        np.savez_compressed(os.path.join(OUT_DIR, f"{name}.npz"),
            ct_synth=ct_crop.astype(np.float16),
            mask=mask_crop.astype(np.uint8),
            ct_healthy=healthy_crop.astype(np.float16),
            steps=steps, seed=seed,
            patient_age=pinfo['age'], patient_sex=0 if pinfo['sex']=='F' else 1,
            patient_smoker=int(pinfo['smoker']), patient_bmi=pinfo['bmi'],
            patient_diabetes=int(pinfo['diabetes']),
            tumor_voxels=n_final,
        )
        
        meta = {
            'name': name, 'steps': steps, 'seed': seed,
            'tumor_voxels': n_final, 'patient': pinfo,
            'shape': list(ct_crop.shape),
        }
        metadata.append(meta)
        print(f"  Saved: {name}.npz ({n_final}vox, {elapsed:.1f}s)")
        
    except Exception as e:
        print(f"  ERROR: {e}")
        continue

# Save metadata
with open(os.path.join(OUT_DIR, "metadata.json"), 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"\nDone! Generated {len(metadata)} samples in {OUT_DIR}")
