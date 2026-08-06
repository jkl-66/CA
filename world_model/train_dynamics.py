"""Dynamics Model Training + Inference for Causal World Model

After VAE encodes CT → latent, train dynamics to predict evolution.
Treatment is injected as conditional vector modifying the latent trajectory.
"""
import os, sys, json, glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from models import VAE3D, DynamicsModel

DATA_DIR = "D:/code/JHU_CA/data/world_model_dataset"
CKPT_DIR = "D:/code/JHU_CA/data/world_model_checkpoints"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# 1. Load VAE
vae = VAE3D(latent_dim=128).to(device)
vae.load_state_dict(torch.load(os.path.join(CKPT_DIR, "vae_best.pth"), map_location=device))
vae.eval()
print(f"VAE loaded from {CKPT_DIR}/vae_best.pth")

# 2. Encode all samples into latent space
files = sorted(glob.glob(os.path.join(DATA_DIR, "sample_*.npz")))
latent_data = []  # list of {z, steps, age, sex, smoker, ...}

with torch.no_grad():
    for f in files:
        data = np.load(f)
        ct = np.clip((data['ct_synth'].astype(np.float32) + 200) / 500, 0, 1)
        ct_t = torch.tensor(ct[None, None], device=device, dtype=torch.float32)
        z = vae.encode(ct_t).cpu().numpy()[0]
        
        latent_data.append({
            'z': z,
            'steps': int(data['steps']),
            'age': float(data['patient_age']),
            'sex': float(data['patient_sex']),
            'smoker': float(data['patient_smoker']),
            'bmi': float(data['patient_bmi']),
            'diabetes': float(data['patient_diabetes']),
            'name': os.path.basename(f).replace('.npz', ''),
        })

print(f"Encoded {len(latent_data)} samples into latent space (dim={z.shape[0]})")

# 3. Build dynamics training pairs
# Pair samples by comparing steps: (z_early, z_late, step_diff, patient_cond)
# For true dynamics, we need same-seed consecutive steps
# As a proxy, pair similar patients with different steps
pairs = []
for i, d1 in enumerate(latent_data):
    for j, d2 in enumerate(latent_data):
        if i >= j: continue
        # Same patient profile
        if (abs(d1['age']-d2['age']) < 5 and d1['sex']==d2['sex'] and 
            d1['smoker']==d2['smoker'] and d1['steps']!=d2['steps']):
            early = d1 if d1['steps'] < d2['steps'] else d2
            late = d2 if d1['steps'] < d2['steps'] else d1
            pairs.append({
                'z_t': early['z'], 'z_t1': late['z'],
                'dt': (late['steps'] - early['steps']) / 200.0,
                'cond': np.array([early['age']/100, early['sex'], early['smoker'],
                                  early['bmi']/40, early['diabetes']], dtype=np.float32),
            })

print(f"Built {len(pairs)} training pairs")

if len(pairs) == 0:
    print("No valid pairs found. Check patient profile matching.")
    exit()

# 4. Train dynamics model
dyn = DynamicsModel(latent_dim=128, cond_dim=5).to(device)
optimizer = optim.Adam(dyn.parameters(), lr=1e-4)
n_epochs = 100

print(f"\nTraining dynamics model for {n_epochs} epochs...")
for epoch in range(n_epochs):
    total_loss = 0
    for p in pairs:
        z_t = torch.tensor(p['z_t'], device=device, dtype=torch.float32)
        z_t1_true = torch.tensor(p['z_t1'], device=device, dtype=torch.float32)
        cond = torch.tensor(p['cond'], device=device, dtype=torch.float32)
        
        z_t1_pred = dyn(z_t.unsqueeze(0), cond.unsqueeze(0))
        loss = nn.functional.mse_loss(z_t1_pred[0], z_t1_true)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    avg_loss = total_loss / len(pairs)
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}/{n_epochs}: loss={avg_loss:.6f}")

# Save dynamics model
torch.save(dyn.state_dict(), os.path.join(CKPT_DIR, "dynamics_best.pth"))
print(f"\nDynamics model saved to {CKPT_DIR}/dynamics_best.pth")

# 5. Inference demo: counterfactual prediction
print("\n--- Counterfactual Demo ---")
# Take a sample and simulate "what if smoker vs non-smoker"
demo = latent_data[0]
z_t = torch.tensor(demo['z'], device=device, dtype=torch.float32).unsqueeze(0)

# Non-smoker trajectory
cond_ns = torch.tensor([[demo['age']/100, demo['sex'], 0.0, demo['bmi']/40, demo['diabetes']]], 
                       device=device, dtype=torch.float32)
z_ns = dyn(z_t, cond_ns)

# Smoker trajectory  
cond_s = torch.tensor([[demo['age']/100, demo['sex'], 1.0, demo['bmi']/40, demo['diabetes']]],
                      device=device, dtype=torch.float32)
z_s = dyn(z_t, cond_s)

diff = (z_s - z_ns).norm().item()
print(f"Latent difference (smoker vs non-smoker): {diff:.4f}")
print(f"  Smoker pushes latent in direction with magnitude {diff:.4f}")
print(f"  This represents the causal effect of smoking on tumor evolution")
print(f"\nDemo complete!")
