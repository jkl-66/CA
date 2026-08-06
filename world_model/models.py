"""World Model: VAE + Dynamics Model + Conditional Decoder"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv3dBlock(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=2, p=1):
        super().__init__()
        self.conv = nn.Conv3d(in_c, out_c, k, s, p)
        self.bn = nn.BatchNorm3d(out_c)
        self.act = nn.LeakyReLU(0.2)
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ConvTranspose3dBlock(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=2, p=1, op=1):
        super().__init__()
        self.conv = nn.ConvTranspose3d(in_c, out_c, k, s, p, output_padding=op)
        self.bn = nn.BatchNorm3d(out_c)
        self.act = nn.LeakyReLU(0.2)
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Encoder3D(nn.Module):
    """3D CNN encoder: CT crop -> latent mu/logvar"""
    def __init__(self, in_ch=1, latent_dim=128, base_ch=32):
        super().__init__()
        self.net = nn.Sequential(
            Conv3dBlock(in_ch, base_ch),          # D/2
            Conv3dBlock(base_ch, base_ch*2),       # D/4
            Conv3dBlock(base_ch*2, base_ch*4),     # D/8 (10x10x22)
            Conv3dBlock(base_ch*4, base_ch*8, k=2, s=2, p=0),  # D/16 (5x5x11)
            nn.AdaptiveAvgPool3d((4, 4, 4)),
        )
        self.fc_mu = nn.Linear(base_ch*8 * 4*4*4, latent_dim)
        self.fc_logvar = nn.Linear(base_ch*8 * 4*4*4, latent_dim)
    
    def forward(self, x):
        h = self.net(x).view(x.size(0), -1)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder3D(nn.Module):
    """Latent -> reconstructed 3D volume"""
    def __init__(self, latent_dim=128, out_ch=1, base_ch=32):
        super().__init__()
        self.fc = nn.Linear(latent_dim, base_ch*8 * 4*4*4)
        self.net = nn.Sequential(
            ConvTranspose3dBlock(base_ch*8, base_ch*4, k=4, s=2, p=1), # 8x8x8
            ConvTranspose3dBlock(base_ch*4, base_ch*2, k=4, s=2, p=1), # 16x16x16
            ConvTranspose3dBlock(base_ch*2, base_ch, k=4, s=2, p=1),   # 32x32x32
            ConvTranspose3dBlock(base_ch, base_ch//2, k=4, s=2, p=1),  # 64x64x64
            nn.Conv3d(base_ch//2, out_ch, 3, 1, 1),
            nn.Sigmoid(),
        )
    
    def forward(self, z, target_shape=None):
        h = self.fc(z).view(z.size(0), -1, 4, 4, 4)
        out = self.net(h)  # (B, 1, 64, 64, 64)
        if target_shape is not None:
            out = F.interpolate(out, size=target_shape, mode='trilinear', align_corners=False)
        return out


class VAE3D(nn.Module):
    """Full 3D VAE"""
    def __init__(self, latent_dim=128):
        super().__init__()
        self.encoder = Encoder3D(latent_dim=latent_dim)
        self.decoder = Decoder3D(latent_dim=latent_dim)
        self.latent_dim = latent_dim
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z, target_shape=x.shape[2:])
        return recon, mu, logvar, z
    
    def encode(self, x):
        mu, logvar = self.encoder(x)
        return self.reparameterize(mu, logvar)
    
    def decode(self, z, target_shape):
        return self.decoder(z, target_shape)


class DynamicsModel(nn.Module):
    """Predict delta in latent space given current latent + conditions
    z_{t+1} = z_t + MLP(z_t, treatment, time, patient)
    """
    def __init__(self, latent_dim=128, cond_dim=6, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent_dim),
        )
    
    def forward(self, z_t, cond):
        """z_t: (B, latent_dim), cond: (B, cond_dim) -> delta_z: (B, latent_dim)"""
        delta = self.net(torch.cat([z_t, cond], dim=1))
        return z_t + delta


class ConditionalDecoder3D(nn.Module):
    """Decoder that takes (z, healthy_CT_condition) -> synthetic CT with tumor"""
    def __init__(self, latent_dim=128, base_ch=32):
        super().__init__()
        # Takes concatenated (latent + healthy_CT_features)
        self.fc = nn.Linear(latent_dim + base_ch*8, base_ch*8 * 4*4*4)
        self.decoder = Decoder3D(latent_dim=base_ch*8, base_ch=base_ch)
    
    def forward(self, z, ct_cond_features):
        h = torch.cat([z, ct_cond_features], dim=1)
        return self.decoder(h)
