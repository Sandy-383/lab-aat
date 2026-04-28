"""
Variational Autoencoder for PlantVillage crop disease imagery.

Architecture:
  Encoder  → μ, log σ²  (latent dim = LATENT_DIM)
  Reparameterization trick: z = μ + σ·ε,  ε ~ N(0,I)
  Decoder  → reconstructed leaf image

Loss:
  L = MSE(x̂, x)  +  β · KL(q(z|x) || p(z))
  KL = -0.5 · Σ (1 + log σ² - μ² - σ²)
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np

from dataset import get_dataloaders

# ── Hyper-parameters ──────────────────────────────────────────────────────────
IMAGE_SIZE   = 128
LATENT_DIM   = 128
BETA         = 1.0        # KL weight  (increase for β-VAE disentanglement)
BATCH_SIZE   = 64
EPOCHS       = 50
LR           = 1e-3
DATA_DIR     = "data/plantdisease/PlantVillage/PlantVillage"
CHECKPOINT   = "checkpoints/vae_best.pt"
# ─────────────────────────────────────────────────────────────────────────────


# ── Encoder ───────────────────────────────────────────────────────────────────
class Encoder(nn.Module):
    """CNN encoder that maps (B,3,128,128) → (μ, log σ²) each of shape (B, LATENT_DIM)."""

    def __init__(self, latent_dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            # 3 × 128 × 128  →  32 × 64 × 64
            nn.Conv2d(3,   32,  4, stride=2, padding=1), nn.BatchNorm2d(32),  nn.LeakyReLU(0.2),
            # 32 × 64 × 64  →  64 × 32 × 32
            nn.Conv2d(32,  64,  4, stride=2, padding=1), nn.BatchNorm2d(64),  nn.LeakyReLU(0.2),
            # 64 × 32 × 32  →  128 × 16 × 16
            nn.Conv2d(64,  128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            # 128 × 16 × 16 →  256 × 8 × 8
            nn.Conv2d(128, 256, 4, stride=2, padding=1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
        )
        flat = 256 * 8 * 8          # 16 384
        self.fc_mu     = nn.Linear(flat, latent_dim)
        self.fc_logvar = nn.Linear(flat, latent_dim)

    def forward(self, x):
        h = self.conv(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)


# ── Decoder ───────────────────────────────────────────────────────────────────
class Decoder(nn.Module):
    """Transposed-CNN decoder that maps (B, LATENT_DIM) → (B,3,128,128)."""

    def __init__(self, latent_dim: int):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 8 * 8)
        self.deconv = nn.Sequential(
            # 256 × 8 × 8  →  128 × 16 × 16
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            # 128 × 16 × 16 →  64 × 32 × 32
            nn.ConvTranspose2d(128, 64,  4, stride=2, padding=1), nn.BatchNorm2d(64),  nn.ReLU(),
            # 64 × 32 × 32  →  32 × 64 × 64
            nn.ConvTranspose2d(64,  32,  4, stride=2, padding=1), nn.BatchNorm2d(32),  nn.ReLU(),
            # 32 × 64 × 64  →  3 × 128 × 128
            nn.ConvTranspose2d(32,  3,   4, stride=2, padding=1), nn.Sigmoid(),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, 256, 8, 8)
        return self.deconv(h)


# ── VAE ───────────────────────────────────────────────────────────────────────
class VAE(nn.Module):

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)
        self.latent_dim = latent_dim

    # ── Reparameterization trick ──────────────────────────────────────────────
    def reparameterize(self, mu, logvar):
        """z = μ + σ·ε  where  ε ~ N(0,I).  During eval, returns μ directly."""
        if self.training:
            std = torch.exp(0.5 * logvar)          # σ = exp(log σ² / 2)
            eps = torch.randn_like(std)            # ε ~ N(0,I)
            return mu + eps * std
        return mu                                  # deterministic at inference

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decoder(z)
        return x_hat, mu, logvar

    def encode(self, x):
        mu, logvar = self.encoder(x)
        return self.reparameterize(mu, logvar), mu, logvar

    def decode(self, z):
        return self.decoder(z)

    def sample(self, n: int, device):
        """Generate n synthetic leaf images by sampling z ~ N(0,I)."""
        z = torch.randn(n, self.latent_dim, device=device)
        with torch.no_grad():
            return self.decode(z)


# ── Loss ──────────────────────────────────────────────────────────────────────
def vae_loss(x, x_hat, mu, logvar, beta: float = BETA):
    """
    Total VAE loss = Reconstruction (MSE) + β · KL divergence.
    KL = -0.5 · Σ (1 + log σ² - μ² - σ²)  [closed form for Gaussian prior]
    """
    recon = F.mse_loss(x_hat, x, reduction='sum') / x.size(0)
    kl    = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    return recon + beta * kl, recon.item(), kl.item()


# ── Training loop ─────────────────────────────────────────────────────────────
def train(data_dir: str = DATA_DIR, epochs: int = EPOCHS,
          batch_size: int = BATCH_SIZE, lr: float = LR,
          latent_dim: int = LATENT_DIM, beta: float = BETA,
          checkpoint_path: str = CHECKPOINT):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, class_names = get_dataloaders(data_dir, batch_size)

    model = VAE(latent_dim).to(device)
    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    history = {"train_loss": [], "val_loss": [], "recon": [], "kl": []}
    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        t_loss = t_recon = t_kl = 0.0
        for imgs, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [train]",
                            leave=False):
            imgs = imgs.to(device)
            optimizer.zero_grad()
            x_hat, mu, logvar = model(imgs)
            loss, recon, kl = vae_loss(imgs, x_hat, mu, logvar, beta)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss  += loss.item()
            t_recon += recon
            t_kl    += kl

        n = len(train_loader)
        history["train_loss"].append(t_loss / n)
        history["recon"].append(t_recon / n)
        history["kl"].append(t_kl / n)

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for imgs, _ in val_loader:
                imgs = imgs.to(device)
                x_hat, mu, logvar = model(imgs)
                loss, _, _ = vae_loss(imgs, x_hat, mu, logvar, beta)
                v_loss += loss.item()
        v_loss /= len(val_loader)
        history["val_loss"].append(v_loss)

        scheduler.step()

        print(f"Epoch {epoch:03d} | train {history['train_loss'][-1]:.4f} "
              f"| val {v_loss:.4f} | recon {history['recon'][-1]:.4f} "
              f"| KL {history['kl'][-1]:.4f}")

        if v_loss < best_val:
            best_val = v_loss
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "class_names": class_names,
                        "latent_dim": latent_dim}, checkpoint_path)
            print(f"  ✓ checkpoint saved (val={v_loss:.4f})")

    print(f"\nTraining complete. Best val loss: {best_val:.4f}")
    np.save("checkpoints/history.npy", history)
    return model, history, class_names


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train()
