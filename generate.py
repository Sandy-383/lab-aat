"""
Synthetic disease pattern generation using the trained PlantVillage VAE.

Modes:
  1. random_sample    — z ~ N(0,I) → decode  (unconditioned generation)
  2. class_conditioned — sample near the mean μ of a specific disease class
  3. interpolate       — smooth path between two class centroids
  4. anomaly_score     — rank test images by reconstruction error (surveillance)

Usage:
  python generate.py --mode random    --n 16
  python generate.py --mode class     --class_name "Tomato_Early_blight" --n 16
  python generate.py --mode interp    --class_a Healthy --class_b "Tomato_Late_blight"
  python generate.py --mode anomaly   --test_dir data/field_images/
"""

import argparse
import os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import datasets
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from dataset import EVAL_TRANSFORMS, DATA_DIR
from vae_plantvillage import VAE, CHECKPOINT

os.makedirs("outputs", exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Helpers ───────────────────────────────────────────────────────────────────
def load_model(checkpoint_path: str = CHECKPOINT):
    ckpt  = torch.load(checkpoint_path, map_location=DEVICE)
    model = VAE(latent_dim=ckpt["latent_dim"]).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["class_names"]


@torch.no_grad()
def class_mean_z(model, class_names, target_class: str,
                 data_dir: str = DATA_DIR, max_imgs: int = 128):
    """Compute mean latent code μ for a given class."""
    full_ds   = datasets.ImageFolder(root=data_dir, transform=EVAL_TRANSFORMS)
    class_idx = class_names.index(target_class)
    imgs      = [full_ds[i][0] for i, lbl in enumerate(full_ds.targets)
                 if lbl == class_idx][:max_imgs]
    batch     = torch.stack(imgs).to(DEVICE)
    _, mu, _  = model.encode(batch)
    return mu.mean(0)


def _save_grid(tensor, path, title, nrow=8):
    grid = make_grid(tensor.cpu(), nrow=nrow, normalize=True, padding=2)
    fig, ax = plt.subplots(figsize=(nrow * 1.6, (len(tensor) // nrow + 1) * 1.6))
    ax.imshow(grid.permute(1, 2, 0).numpy())
    ax.axis("off")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved  {path}")


# ── Mode 1: Random unconditioned sampling ─────────────────────────────────────
@torch.no_grad()
def random_sample(model, n: int = 16, save: str = "outputs/synthetic_random.png"):
    imgs = model.sample(n, DEVICE)
    _save_grid(imgs, save, f"Synthetic leaves — z ~ N(0,I)  (n={n})")


# ── Mode 2: Class-conditioned generation ──────────────────────────────────────
@torch.no_grad()
def class_conditioned(model, class_names, target_class: str,
                       n: int = 16, noise_scale: float = 0.5,
                       save: str = None):
    """Sample around the mean latent code of a disease class."""
    mu_c  = class_mean_z(model, class_names, target_class)
    noise = torch.randn(n, model.latent_dim, device=DEVICE) * noise_scale
    z     = mu_c.unsqueeze(0).expand(n, -1) + noise
    imgs  = model.decode(z)

    if save is None:
        safe = target_class.replace(" ", "_")
        save = f"outputs/synthetic_{safe}.png"
    _save_grid(imgs, save,
               f"Class-conditioned synthesis: '{target_class}'  (noise σ={noise_scale})")


# ── Mode 3: Interpolation between two classes ─────────────────────────────────
@torch.no_grad()
def interpolate(model, class_names, class_a: str, class_b: str,
                steps: int = 12, save: str = "outputs/interpolation.png"):
    za = class_mean_z(model, class_names, class_a)
    zb = class_mean_z(model, class_names, class_b)

    alphas = torch.linspace(0, 1, steps, device=DEVICE)
    zs     = torch.stack([(1 - a) * za + a * zb for a in alphas])
    imgs   = model.decode(zs)

    _save_grid(imgs, save,
               f"Disease progression: '{class_a}' → '{class_b}'",
               nrow=steps)


# ── Mode 4: Anomaly / surveillance scoring ────────────────────────────────────
@torch.no_grad()
def anomaly_score(model, test_dir: str,
                  save: str = "outputs/anomaly_scores.png",
                  top_k: int = 8):
    """
    Score each test image by its reconstruction error.
    High error  →  anomalous / unseen disease pattern.
    """
    from torch.utils.data import DataLoader
    from torchvision import transforms
    import torch.nn.functional as F

    transform = EVAL_TRANSFORMS
    ds     = datasets.ImageFolder(root=test_dir, transform=transform)
    loader = DataLoader(ds, batch_size=32, shuffle=False)

    scores, paths, all_imgs, all_recons = [], [], [], []

    for imgs, labels in tqdm(loader, desc="Scoring anomalies"):
        imgs = imgs.to(DEVICE)
        x_hat, _, _ = model(imgs)
        err = F.mse_loss(x_hat, imgs, reduction='none') \
                .mean(dim=[1, 2, 3]).cpu().numpy()
        scores.extend(err.tolist())
        all_imgs.extend(imgs.cpu())
        all_recons.extend(x_hat.cpu())

    scores = np.array(scores)
    top_idx = np.argsort(scores)[::-1][:top_k]

    orig_top  = torch.stack([all_imgs[i]   for i in top_idx])
    recon_top = torch.stack([all_recons[i] for i in top_idx])
    combined  = torch.cat([orig_top, recon_top], dim=0)

    _save_grid(combined, save,
               f"Top-{top_k} anomalies (highest reconstruction error)\n"
               "Top row: input | Bottom row: VAE reconstruction",
               nrow=top_k)

    print(f"\nAnomaly score stats:")
    print(f"  Mean : {scores.mean():.4f}")
    print(f"  Max  : {scores.max():.4f}")
    print(f"  Min  : {scores.min():.4f}")
    np.save("outputs/anomaly_scores.npy", scores)


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="PlantVillage VAE Generator")
    parser.add_argument("--mode",       default="random",
                        choices=["random", "class", "interp", "anomaly"])
    parser.add_argument("--n",          type=int,   default=16)
    parser.add_argument("--class_name", type=str,   default=None)
    parser.add_argument("--class_a",    type=str,   default=None)
    parser.add_argument("--class_b",    type=str,   default=None)
    parser.add_argument("--noise",      type=float, default=0.5)
    parser.add_argument("--test_dir",   type=str,   default=None)
    parser.add_argument("--checkpoint", type=str,   default=CHECKPOINT)
    args = parser.parse_args()

    model, class_names = load_model(args.checkpoint)
    print(f"Model loaded. Latent dim={model.latent_dim} | Classes={len(class_names)}")

    if args.mode == "random":
        random_sample(model, n=args.n)

    elif args.mode == "class":
        target = args.class_name or class_names[0]
        if target not in class_names:
            print(f"Unknown class '{target}'. Available:\n  " +
                  "\n  ".join(class_names))
            return
        class_conditioned(model, class_names, target,
                          n=args.n, noise_scale=args.noise)

    elif args.mode == "interp":
        ca = args.class_a or next((c for c in class_names if "healthy" in c.lower()),
                                  class_names[0])
        cb = args.class_b or next((c for c in class_names if "healthy" not in c.lower()),
                                  class_names[1])
        interpolate(model, class_names, ca, cb)

    elif args.mode == "anomaly":
        if not args.test_dir:
            print("--test_dir required for anomaly mode.")
            return
        anomaly_score(model, args.test_dir)


if __name__ == "__main__":
    main()
