"""
Latent space visualizations for the trained PlantVillage VAE.

Produces:
  1. outputs/reconstruction_grid.png  — original vs reconstructed leaves
  2. outputs/latent_umap.png          — UMAP of latent codes coloured by disease
  3. outputs/latent_tsne.png          — t-SNE of latent codes
  4. outputs/latent_traversal.png     — interpolation between two disease classes
  5. outputs/loss_curves.png          — training history
"""

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torchvision.utils import make_grid
from sklearn.manifold import TSNE
from tqdm import tqdm
import os

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("umap-learn not installed — skipping UMAP plot. pip install umap-learn")

from dataset import get_dataloaders, EVAL_TRANSFORMS
from vae_plantvillage import VAE, DATA_DIR, CHECKPOINT

os.makedirs("outputs", exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Load model ────────────────────────────────────────────────────────────────
def load_model(checkpoint_path: str = CHECKPOINT):
    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    model = VAE(latent_dim=ckpt["latent_dim"]).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["class_names"]


# ── Encode full val set ───────────────────────────────────────────────────────
@torch.no_grad()
def encode_dataset(model, val_loader):
    """Returns (z_all, labels_all) as numpy arrays."""
    zs, ys = [], []
    for imgs, labels in tqdm(val_loader, desc="Encoding val set"):
        imgs = imgs.to(DEVICE)
        _, mu, _ = model.encode(imgs)     # use μ for stable embedding
        zs.append(mu.cpu().numpy())
        ys.append(labels.numpy())
    return np.concatenate(zs), np.concatenate(ys)


# ── 1. Reconstruction grid ────────────────────────────────────────────────────
@torch.no_grad()
def plot_reconstructions(model, val_loader, n: int = 8,
                         save: str = "outputs/reconstruction_grid.png"):
    imgs, _ = next(iter(val_loader))
    imgs = imgs[:n].to(DEVICE)
    x_hat, _, _ = model(imgs)

    originals    = imgs.cpu()
    recons       = x_hat.cpu()
    combined     = torch.cat([originals, recons], dim=0)  # 2n images
    grid         = make_grid(combined, nrow=n, normalize=True, padding=2)

    fig, ax = plt.subplots(figsize=(n * 1.6, 3.5))
    ax.imshow(grid.permute(1, 2, 0).numpy())
    ax.axis("off")
    ax.set_title("Top row: original | Bottom row: VAE reconstruction", fontsize=11)
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)
    print(f"Saved {save}")


# ── 2. UMAP latent space ──────────────────────────────────────────────────────
def plot_umap(z, y, class_names, save: str = "outputs/latent_umap.png"):
    if not UMAP_AVAILABLE:
        return
    print("Running UMAP (this may take a few minutes)...")
    reducer  = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    z2       = reducer.fit_transform(z)
    _scatter(z2, y, class_names, "UMAP of Latent Space (coloured by disease class)",
             save)


# ── 3. t-SNE latent space ─────────────────────────────────────────────────────
def plot_tsne(z, y, class_names, save: str = "outputs/latent_tsne.png"):
    print("Running t-SNE (this may take a few minutes)...")
    # Use a subsample for speed if dataset is large
    MAX = 5000
    if len(z) > MAX:
        idx = np.random.choice(len(z), MAX, replace=False)
        z, y = z[idx], y[idx]
    z2 = TSNE(n_components=2, perplexity=40, random_state=42,
              n_iter=1000).fit_transform(z)
    _scatter(z2, y, class_names, "t-SNE of Latent Space (coloured by disease class)",
             save)


def _scatter(z2, y, class_names, title, save):
    n_cls   = len(class_names)
    cmap    = plt.cm.get_cmap("tab20", n_cls)
    fig, ax = plt.subplots(figsize=(14, 10))

    for c in range(n_cls):
        mask = y == c
        ax.scatter(z2[mask, 0], z2[mask, 1],
                   color=cmap(c), alpha=0.45, s=6, linewidths=0)

    patches = [mpatches.Patch(color=cmap(i),
                              label=class_names[i].replace("_", " ")[:28])
               for i in range(n_cls)]
    ax.legend(handles=patches, bbox_to_anchor=(1.01, 1), loc="upper left",
              fontsize=6, ncol=2, framealpha=0.7)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("dim 1");  ax.set_ylabel("dim 2")
    fig.tight_layout()
    fig.savefig(save, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save}")


# ── 4. Latent traversal (healthy ↔ diseased) ─────────────────────────────────
@torch.no_grad()
def plot_traversal(model, val_loader, class_names,
                   class_a: str = None, class_b: str = None,
                   steps: int = 10, save: str = "outputs/latent_traversal.png"):
    """
    Interpolates in latent space between the mean code of class_a and class_b.
    Defaults to the first healthy class vs. the first disease class.
    """
    from torchvision import datasets
    full_ds = datasets.ImageFolder(root=DATA_DIR, transform=EVAL_TRANSFORMS)

    # Pick default classes: first containing "healthy" vs. first disease
    if class_a is None:
        healthy = [c for c in class_names if "healthy" in c.lower()]
        class_a = healthy[0] if healthy else class_names[0]
    if class_b is None:
        diseased = [c for c in class_names if "healthy" not in c.lower()]
        class_b = diseased[0] if diseased else class_names[1]

    idx_a = class_names.index(class_a)
    idx_b = class_names.index(class_b)

    def mean_z(class_idx, max_imgs=64):
        imgs = [full_ds[i][0] for i, lbl in enumerate(full_ds.targets)
                if lbl == class_idx][:max_imgs]
        batch = torch.stack(imgs).to(DEVICE)
        _, mu, _ = model.encode(batch)
        return mu.mean(0)

    za = mean_z(idx_a)
    zb = mean_z(idx_b)

    alphas = torch.linspace(0, 1, steps, device=DEVICE)
    interp = torch.stack([(1 - a) * za + a * zb for a in alphas])
    imgs   = model.decode(interp).cpu()

    grid = make_grid(imgs, nrow=steps, normalize=True, padding=2)
    fig, ax = plt.subplots(figsize=(steps * 1.6, 2.2))
    ax.imshow(grid.permute(1, 2, 0).numpy())
    ax.axis("off")
    ax.set_title(f"Latent traversal:  '{class_a}'  →  '{class_b}'", fontsize=10)
    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)
    print(f"Saved {save}")


# ── 5. Loss curves ────────────────────────────────────────────────────────────
def plot_loss_curves(history_path: str = "checkpoints/history.npy",
                     save: str = "outputs/loss_curves.png"):
    if not os.path.exists(history_path):
        print("No history file found, skipping loss curves.")
        return
    h   = np.load(history_path, allow_pickle=True).item()
    eps = range(1, len(h["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(eps, h["train_loss"], label="train")
    axes[0].plot(eps, h["val_loss"],   label="val")
    axes[0].set_title("Total VAE Loss"); axes[0].legend(); axes[0].set_xlabel("Epoch")

    axes[1].plot(eps, h["recon"], color="tab:orange")
    axes[1].set_title("Reconstruction Loss (MSE)"); axes[1].set_xlabel("Epoch")

    axes[2].plot(eps, h["kl"], color="tab:green")
    axes[2].set_title("KL Divergence"); axes[2].set_xlabel("Epoch")

    fig.tight_layout()
    fig.savefig(save, dpi=150)
    plt.close(fig)
    print(f"Saved {save}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model, class_names = load_model()
    _, val_loader, _   = get_dataloaders(DATA_DIR, batch_size=128)

    plot_reconstructions(model, val_loader)
    plot_loss_curves()

    z, y = encode_dataset(model, val_loader)
    plot_umap(z, y, class_names)
    plot_tsne(z, y, class_names)
    plot_traversal(model, val_loader, class_names)

    print("\nAll visualizations saved to outputs/")
