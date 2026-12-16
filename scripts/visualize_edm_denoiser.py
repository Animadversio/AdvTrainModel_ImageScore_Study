"""
Visualize EDM UNet denoiser output on CIFAR-10 validation images.

For each of the 4 EDM CIFAR-10 model variants, picks 1 image per class,
adds Gaussian noise at a specified sigma, then shows:
  Row 1: original images
  Row 2: noisy images
  Row 3: denoiser output  net(x + noise, sigma, class_labels)

Noise levels:
  - sigma_atk  ≈ 0.018  (L2 eps=0.5 on [0,1] ↔ per-pixel std in EDM [-1,1] scale)
  - sigma_vis  = 0.5    (visually clear noise for illustration)

EDM image convention: x = pixel/127.5 - 1  →  x ∈ [-1, 1]

Usage:
    python scripts/visualize_edm_denoiser.py
    python scripts/visualize_edm_denoiser.py --sigma 0.1 0.5 1.0
"""

import argparse
import os
import sys
import math
import pickle
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torchvision import datasets, transforms

EDM_REPO = '/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/edm'
sys.path.insert(0, EDM_REPO)
import dnnlib  # noqa: E402

CKPT_DIR = (
    '/groups/binxuwang/binxuwanglab/Harvard_Transfer/'
    'Datasets/EDM_datasets/edm_ckpts'
)
DATA_PATH = '/groups/binxuwang/binxuwanglab/Harvard_Transfer/Datasets'

MODELS = {
    'uncond-ve': 'edm-cifar10-32x32-uncond-ve.pkl',
    'uncond-vp': 'edm-cifar10-32x32-uncond-vp.pkl',
    'cond-ve':   'edm-cifar10-32x32-cond-ve.pkl',
    'cond-vp':   'edm-cifar10-32x32-cond-vp.pkl',
}

CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

# L2 eps=0.5 on [0,1] images → EDM per-pixel sigma
# EDM scale: x_edm = 2*x_01 - 1, so eps_edm = 2 * eps_01
# sigma = eps_edm / sqrt(3*32*32)
SIGMA_ATK = 2 * 0.5 / math.sqrt(3 * 32 * 32)  # ≈ 0.018


def pick_one_per_class(data_path, seed=0):
    """Return one val image per class in [0,1] as (10,3,32,32) tensor."""
    tf = transforms.ToTensor()
    ds = datasets.CIFAR10(root=data_path, train=False, download=False, transform=tf)
    rng = np.random.default_rng(seed)
    by_class = [[] for _ in range(10)]
    for img, lbl in ds:
        by_class[lbl].append(img)
    imgs, labels = [], []
    for c in range(10):
        idx = rng.integers(len(by_class[c]))
        imgs.append(by_class[c][idx])
        labels.append(c)
    return torch.stack(imgs), torch.tensor(labels)


def to_edm(imgs_01):
    """[0,1] → [-1,1] (EDM convention)"""
    return imgs_01 * 2 - 1


def from_edm(imgs_edm):
    """[-1,1] → [0,1], clamped"""
    return ((imgs_edm + 1) / 2).clamp(0, 1)


def load_edm(name, device):
    pkl = os.path.join(CKPT_DIR, MODELS[name])
    with dnnlib.util.open_url(pkl) as f:
        net = pickle.load(f)['ema'].to(device)
    return net


def run_denoiser(net, imgs_01, labels, sigma, device):
    """
    imgs_01: (10,3,32,32) in [0,1]
    Returns: noisy in [0,1], denoised in [0,1]
    """
    x_clean = to_edm(imgs_01).to(device)
    noise = torch.randn_like(x_clean) * sigma
    x_noisy = x_clean + noise

    # Class conditioning for cond models
    class_labels = None
    if net.label_dim:
        class_labels = torch.eye(net.label_dim, device=device)[labels.to(device)]

    with torch.no_grad():
        sigma_t = torch.tensor([sigma], dtype=torch.float32, device=device)
        x_denoised = net(x_noisy, sigma_t, class_labels)

    return from_edm(x_noisy).cpu(), from_edm(x_denoised).cpu()


def img_to_np(t):
    """(3,H,W) tensor [0,1] → (H,W,3) uint8 numpy"""
    return (t.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)


def make_denoiser_figure(model_name, imgs_01, labels, sigma, device, upsample=5):
    net = load_edm(model_name, device)
    print(f"  {model_name}: sigma_min={net.sigma_min:.3f}  sigma_max={net.sigma_max:.1f}  "
          f"label_dim={net.label_dim}")

    noisy, denoised = run_denoiser(net, imgs_01, labels, sigma, device)

    n = imgs_01.shape[0]  # 10
    H, W = 32 * upsample, 32 * upsample
    rows = [imgs_01, noisy, denoised]
    row_labels = ['Original', f'Noisy (σ={sigma:.3f})', 'Denoised']

    fig = plt.figure(figsize=(n * 1.1 + 0.3, 3 * 1.2 + 0.8))
    gs = gridspec.GridSpec(3, n, figure=fig, hspace=0.05, wspace=0.03,
                           top=0.88, bottom=0.02, left=0.08, right=0.99)

    for row_i, (row_imgs, rlabel) in enumerate(zip(rows, row_labels)):
        for col_i in range(n):
            ax = fig.add_subplot(gs[row_i, col_i])
            img_np = img_to_np(row_imgs[col_i])
            ax.imshow(img_np, interpolation='nearest')
            ax.axis('off')
            if col_i == 0:
                ax.set_ylabel(rlabel, fontsize=7.5, rotation=90, labelpad=3, va='center')
            if row_i == 0:
                ax.set_title(CIFAR10_CLASSES[labels[col_i]], fontsize=7, pad=2)

    sigma_atk_str = f"σ_atk≈{SIGMA_ATK:.3f}"
    fig.suptitle(
        f"EDM CIFAR-10 {model_name} — UNet denoiser output  "
        f"[σ={sigma:.3f},  attack equiv: {sigma_atk_str}]",
        fontsize=9, y=0.97
    )
    return fig


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--sigma', type=float, nargs='+', default=[SIGMA_ATK, 0.5],
                   help='Noise sigma values to visualize (EDM scale, images in [-1,1])')
    p.add_argument('--models', nargs='+', default=list(MODELS.keys()),
                   choices=list(MODELS.keys()))
    p.add_argument('--out', type=str,
                   default='/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/figures')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--upsample', type=int, default=5)
    return p.parse_args()


if __name__ == '__main__':
    args = get_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out, exist_ok=True)

    print("Loading CIFAR-10 val images...")
    imgs_01, labels = pick_one_per_class(DATA_PATH, seed=args.seed)
    print(f"Images: {imgs_01.shape}  labels: {labels.tolist()}")
    print(f"Attack sigma (L2 eps=0.5 equivalent): {SIGMA_ATK:.4f}")

    for sigma in args.sigma:
        sigma_str = f"{sigma:.3f}".replace('.', 'p')
        print(f"\n=== sigma = {sigma:.3f} ===")
        for model_name in args.models:
            print(f"Running {model_name}...")
            fig = make_denoiser_figure(model_name, imgs_01, labels, sigma, device,
                                       upsample=args.upsample)
            out_path = os.path.join(
                args.out,
                f'edm_denoiser_{model_name.replace("-","_")}_sigma{sigma_str}.png'
            )
            fig.savefig(out_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"  Saved → {out_path}")

    print("\nDone.")
