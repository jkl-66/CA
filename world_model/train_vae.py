"""Train 3D VAE on generated tumor dataset"""
import os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(__file__))
from dataset import get_dataloader
from models import VAE3D

DATA_DIR = "D:/code/JHU_CA/data/world_model_dataset"
OUT_DIR  = "D:/code/JHU_CA/data/world_model_checkpoints"
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Data
train_loader, train_ds = get_dataloader(DATA_DIR, batch_size=2, split='train')
val_loader,   val_ds   = get_dataloader(DATA_DIR, batch_size=2, split='val')
print(f"Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")

# Model
vae = VAE3D(latent_dim=128).to(device)
optimizer = optim.Adam(vae.parameters(), lr=1e-4, weight_decay=1e-5)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

def vae_loss(recon, target, mu, logvar, beta=0.1):
    recon_loss = nn.functional.mse_loss(recon, target)
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / target.numel()
    return recon_loss + beta * kl_loss, recon_loss, kl_loss

best_val_loss = float('inf')
n_epochs = 200

print(f"\n{'='*50}")
print(f"Training VAE (latent_dim=128, lr=1e-4)")
print(f"{'='*50}")

for epoch in range(n_epochs):
    vae.train()
    train_loss = 0
    for batch in train_loader:
        ct = batch['ct'].to(device)
        recon, mu, logvar, z = vae(ct)
        loss, rl, kl = vae_loss(recon, ct, mu, logvar)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
        optimizer.step()
        train_loss += loss.item()
    
    # Validation
    vae.eval()
    val_loss = 0
    with torch.no_grad():
        for batch in val_loader:
            ct = batch['ct'].to(device)
            recon, mu, logvar, z = vae(ct)
            loss, rl, kl = vae_loss(recon, ct, mu, logvar)
            val_loss += loss.item()
    
    train_loss /= len(train_loader)
    val_loss /= len(val_loader)
    scheduler.step(val_loss)
    
    if (epoch+1) % 10 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:3d}/{n_epochs}  "
              f"Train: {train_loss:.6f}  Val: {val_loss:.6f}  "
              f"LR: {optimizer.param_groups[0]['lr']:.2e}")
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(vae.state_dict(), os.path.join(OUT_DIR, "vae_best.pth"))
        print(f"  -> Saved best model (val_loss={val_loss:.6f})")

print(f"\nDone! Best val_loss: {best_val_loss:.6f}")
