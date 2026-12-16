"""
Test loading and sampling from pretrained EDM CIFAR-10 models.

Verifies both conditional (cond) and unconditional (uncond) variants,
VE and VP noise schedules. Generates a small image grid from each.

Usage:
    python scripts/test_edm_cifar10.py
    python scripts/test_edm_cifar10.py --out figures/edm_samples --n 16 --steps 18
"""

import argparse
import os
import sys
import pickle
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add edm repo to path for dnnlib / torch_utils
EDM_REPO = '/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/edm'
sys.path.insert(0, EDM_REPO)
import dnnlib  # noqa: E402

CKPT_DIR = (
    '/groups/binxuwang/binxuwanglab/Harvard_Transfer/'
    'Datasets/EDM_datasets/edm_ckpts'
)

CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

MODELS = {
    'uncond-ve': 'edm-cifar10-32x32-uncond-ve.pkl',
    'uncond-vp': 'edm-cifar10-32x32-uncond-vp.pkl',
    'cond-ve':   'edm-cifar10-32x32-cond-ve.pkl',
    'cond-vp':   'edm-cifar10-32x32-cond-vp.pkl',
}


# ---------------------------------------------------------------------------
# EDM sampler (Heun 2nd-order, Algorithm 2 from Karras et al. 2022)
# ---------------------------------------------------------------------------

def edm_sampler(net, latents, class_labels=None, num_steps=18,
                sigma_min=0.002, sigma_max=80, rho=7,
                S_churn=0, S_min=0, S_max=float('inf'), S_noise=1):
    sigma_min = max(sigma_min, net.sigma_min)
    sigma_max = min(sigma_max, net.sigma_max)

    step_idx = torch.arange(num_steps, dtype=torch.float64, device=latents.device)
    t_steps = (
        sigma_max ** (1 / rho)
        + step_idx / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

    x = latents.to(torch.float64) * t_steps[0]
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        gamma = min(S_churn / num_steps, np.sqrt(2) - 1) if S_min <= t_cur <= S_max else 0
        t_hat = net.round_sigma(t_cur + gamma * t_cur)
        x_hat = x + (t_hat ** 2 - t_cur ** 2).sqrt() * S_noise * torch.randn_like(x)

        d = (x_hat - net(x_hat, t_hat, class_labels).to(torch.float64)) / t_hat
        x_next = x_hat + (t_next - t_hat) * d

        if i < num_steps - 1:
            d2 = (x_next - net(x_next, t_next, class_labels).to(torch.float64)) / t_next
            x_next = x_hat + (t_next - t_hat) * (0.5 * d + 0.5 * d2)
        x = x_next

    return x


def load_edm_model(name, device='cuda'):
    pkl_path = os.path.join(CKPT_DIR, MODELS[name])
    print(f"Loading {name} from {pkl_path}")
    with dnnlib.util.open_url(pkl_path) as f:
        net = pickle.load(f)['ema'].to(device)
    print(f"  img_resolution={net.img_resolution}  img_channels={net.img_channels}  "
          f"label_dim={net.label_dim}  sigma_min={net.sigma_min}  sigma_max={net.sigma_max}")
    return net


def sample(net, n=16, seed=0, num_steps=18, class_idx=None, device='cuda'):
    """Generate n images. class_idx: int or None (uncond/random-class)."""
    torch.manual_seed(seed)
    latents = torch.randn([n, net.img_channels, net.img_resolution, net.img_resolution],
                          device=device)
    class_labels = None
    if net.label_dim:
        if class_idx is not None:
            # All samples from one class
            idx = torch.full((n,), class_idx, dtype=torch.long, device=device)
        else:
            # Random classes
            idx = torch.randint(net.label_dim, (n,), device=device)
        class_labels = torch.eye(net.label_dim, device=device)[idx]

    with torch.no_grad():
        imgs = edm_sampler(net, latents, class_labels=class_labels, num_steps=num_steps)

    # Rescale [-1,1] → [0,1], clamp
    imgs = ((imgs + 1) / 2).clamp(0, 1).float().cpu()
    return imgs


def make_grid(imgs, nrow=8):
    """imgs: (N,3,H,W) tensor in [0,1]"""
    n, c, h, w = imgs.shape
    ncol = nrow
    nrow_actual = (n + ncol - 1) // ncol
    grid = torch.zeros(c, nrow_actual * h, ncol * w)
    for i, img in enumerate(imgs):
        r, col = divmod(i, ncol)
        grid[:, r*h:(r+1)*h, col*w:(col+1)*w] = img
    return grid.permute(1, 2, 0).numpy()


def test_model(name, out_dir, n=16, steps=18, seed=0):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = load_edm_model(name, device)

    # For cond model, generate 1 image per class (10 classes)
    is_cond = net.label_dim > 0
    if is_cond:
        imgs_list = []
        for c in range(10):
            s = sample(net, n=1, seed=seed + c, num_steps=steps,
                       class_idx=c, device=device)
            imgs_list.append(s)
        imgs = torch.cat(imgs_list)
        title = f"EDM CIFAR-10 {name} — 1 sample per class ({steps} steps)"
        nrow = 10
    else:
        imgs = sample(net, n=n, seed=seed, num_steps=steps, device=device)
        title = f"EDM CIFAR-10 {name} — {n} samples ({steps} steps)"
        nrow = 8

    grid = make_grid(imgs, nrow=nrow)
    fig, ax = plt.subplots(figsize=(nrow * 1.2, ((len(imgs) + nrow - 1) // nrow) * 1.2 + 0.6))
    ax.imshow(grid, interpolation='nearest')
    ax.set_title(title, fontsize=9)
    ax.axis('off')
    if is_cond:
        for i, cls in enumerate(CIFAR10_CLASSES):
            ax.text(i * 32 + 16, -4, cls, ha='center', va='bottom', fontsize=6.5)
    fig.tight_layout()

    out_path = os.path.join(out_dir, f'edm_cifar10_{name.replace("-","_")}_samples.png')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved → {out_path}")
    return out_path


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=str,
                   default='/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/figures')
    p.add_argument('--models', nargs='+',
                   default=['uncond-vp', 'cond-vp'],
                   choices=list(MODELS.keys()),
                   help='Which model variants to test')
    p.add_argument('--n', type=int, default=16, help='Samples for uncond models')
    p.add_argument('--steps', type=int, default=18, help='Sampler steps')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


if __name__ == '__main__':
    args = get_args()
    os.makedirs(args.out, exist_ok=True)

    for name in args.models:
        print(f"\n{'='*50}")
        print(f"Testing: {name}")
        print('='*50)
        out = test_model(name, args.out, n=args.n, steps=args.steps, seed=args.seed)
        print(f"OK: {out}")

    print("\nAll done.")
