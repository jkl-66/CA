"""Local 3D Diffusion model for conditional tumor synthesis.
Takes condition fields + noisy CT → predicts noise (DDPM).
Loss only on repair region R, identity constraint on background.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DownBlock3D(nn.Module):
    def __init__(self, in_c, out_c, time_dim=128):
        super().__init__()
        self.conv1 = nn.Conv3d(in_c, out_c, 3, padding=1)
        self.conv2 = nn.Conv3d(out_c, out_c, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_c)
        self.act = nn.SiLU()
        self.down = nn.Conv3d(out_c, out_c, 3, stride=2, padding=1)
    
    def forward(self, x, t_emb):
        h = self.act(self.conv1(x))
        h = self.conv2(h)
        # Add time embedding
        h = h + self.time_mlp(t_emb).view(-1, h.size(1), 1, 1, 1)
        h = self.act(h)
        skip = h
        h = self.down(h)
        return h, skip


class UpBlock3D(nn.Module):
    def __init__(self, in_c, out_c, skip_c=None, time_dim=128):
        super().__init__()
        if skip_c is None: skip_c = in_c  # default: same as input
        self.up = nn.ConvTranspose3d(in_c, out_c, 3, stride=2, padding=1, output_padding=1)
        self.conv1 = nn.Conv3d(out_c + skip_c, out_c, 3, padding=1)
        self.conv2 = nn.Conv3d(out_c, out_c, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_c)
        self.act = nn.SiLU()
    
    def forward(self, x, skip, t_emb):
        h = self.act(self.up(x))
        # Concatenate skip connection
        h = torch.cat([h, skip], dim=1)
        h = self.act(self.conv1(h))
        h = self.conv2(h)
        h = h + self.time_mlp(t_emb).view(-1, h.size(1), 1, 1, 1)
        return self.act(h)


class UNet3D(nn.Module):
    """Simple 3D UNet for local diffusion denoising"""
    def __init__(self, in_ch=6, base_ch=32, time_dim=128):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim), nn.SiLU(),
            nn.Linear(time_dim, time_dim), nn.SiLU(),
        )
        
        self.enc0 = nn.Conv3d(in_ch, base_ch, 3, padding=1)
        self.enc1 = DownBlock3D(base_ch, base_ch*2, time_dim)
        self.enc2 = DownBlock3D(base_ch*2, base_ch*4, time_dim)
        self.enc3 = DownBlock3D(base_ch*4, base_ch*8, time_dim)
        self.enc4 = DownBlock3D(base_ch*8, base_ch*16, time_dim)
        
        self.mid = nn.Sequential(
            nn.Conv3d(base_ch*16, base_ch*16, 3, padding=1), nn.SiLU(),
            nn.Conv3d(base_ch*16, base_ch*16, 3, padding=1), nn.SiLU(),
        )
        
        self.dec4 = UpBlock3D(base_ch*16, base_ch*8, skip_c=base_ch*16, time_dim=time_dim)
        self.dec3 = UpBlock3D(base_ch*8, base_ch*4, skip_c=base_ch*8, time_dim=time_dim)
        self.dec2 = UpBlock3D(base_ch*4, base_ch*2, skip_c=base_ch*4, time_dim=time_dim)
        self.dec1 = UpBlock3D(base_ch*2, base_ch, skip_c=base_ch*2, time_dim=time_dim)
        
        self.out = nn.Conv3d(base_ch, 1, 3, padding=1)
    
    def forward(self, x, t):
        # Time embedding
        t_emb = self.time_mlp(t)
        
        # Encoder
        h0 = self.enc0(x)
        h1, s1 = self.enc1(h0, t_emb)
        h2, s2 = self.enc2(h1, t_emb)
        h3, s3 = self.enc3(h2, t_emb)
        h4, s4 = self.enc4(h3, t_emb)
        
        # Middle
        h = self.mid(h4)
        
        # Decoder with skip
        h = self.dec4(h, s4, t_emb)
        h = self.dec3(h, s3, t_emb)
        h = self.dec2(h, s2, t_emb)
        h = self.dec1(h, s1, t_emb)
        
        return self.out(h)


def sinusoidal_embedding(t, dim=128):
    """Sinusoidal time embedding for diffusion"""
    half = dim // 2
    freqs = torch.exp(-np.log(10000) * torch.arange(0, half, dtype=torch.float32) / half)
    args = t[:, None] * freqs[None]
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    return embedding


class LocalDiffusion(nn.Module):
    """DDPM with local loss on repair region + identity constraint"""
    def __init__(self, in_ch=6, base_ch=32, timesteps=100):
        super().__init__()
        self.unet = UNet3D(in_ch=in_ch, base_ch=base_ch)
        self.timesteps = timesteps
        
        # DDPM schedule (linear)
        self.beta = torch.linspace(1e-4, 0.02, timesteps)
        self.alpha = 1. - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)
    
    def forward(self, x0, cond, R):
        """Training step.
        
        Args:
            x0: (B,1,D,H,W) ground truth CT (cropped to repair region)
            cond: (B,6,D,H,W) condition channels
            R: (B,1,D,H,W) repair region mask
        """
        B = x0.size(0)
        device = x0.device
        
        # Sample random timestep
        t = torch.randint(0, self.timesteps, (B,), device='cpu')
        
        # Add noise
        alpha_bar_t = self.alpha_bar[t].view(B, 1, 1, 1, 1).to(device)
        noise = torch.randn_like(x0)
        x_t = torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1 - alpha_bar_t) * noise
        
        # UNet input: noisy CT + conditions
        model_input = torch.cat([x_t, cond], dim=1)
        
        # Predict noise
        t_emb = sinusoidal_embedding(t.float(), dim=128).to(device)
        noise_pred = self.unet(model_input, t_emb)
        
        # Loss: only on repair region
        diff_loss = F.mse_loss(noise_pred * R, noise * R, reduction='sum') / (R.sum() + 1)
        
        # Identity loss: background region should not change
        id_loss = F.mse_loss(x_t * (1-R), x0 * (1-R))
        
        return diff_loss + 0.1 * id_loss, diff_loss, id_loss
    
    @property
    def device(self):
        return next(self.unet.parameters()).device
    
    @torch.no_grad()
    def sample(self, cond, R, x_warp=None, steps=None):
        """Sample from diffusion model."""
        if steps is None: steps = self.timesteps
        device = cond.device
        B = cond.size(0)
        
        # Ensure alpha/beta are on correct device
        alpha_bar = self.alpha_bar.to(device)
        alpha = self.alpha.to(device)
        beta = self.beta.to(device)
        
        if x_warp is None:
            x_warp = cond[:, :1]
        
        x = torch.randn_like(x_warp) * R + x_warp * (1 - R)
        
        for i in reversed(range(steps)):
            t = torch.full((B,), i, device='cpu', dtype=torch.long)
            t_emb = sinusoidal_embedding(t.float(), dim=128).to(device)
            
            model_input = torch.cat([x, cond], dim=1)
            noise_pred = self.unet(model_input, t_emb)
            
            alpha_t = alpha[i]
            alpha_bar_t = alpha_bar[i]
            beta_t = beta[i]
            
            if i > 0:
                z = torch.randn_like(x)
            else:
                z = 0
            
            x = (1 / torch.sqrt(alpha_t)) * (
                x - (1 - alpha_t) / torch.sqrt(1 - alpha_bar_t) * noise_pred
            ) + torch.sqrt(beta_t) * z
            
            x = x * R + x_warp * (1 - R)
        
        return x
