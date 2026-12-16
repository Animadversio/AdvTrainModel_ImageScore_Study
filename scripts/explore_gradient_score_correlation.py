"""
Explore correlation between:
  - Classifier input gradient: g = d(logit[y]) / d(x)  (adv-trained model)
  - EDM score estimate:        s = (D(x,σ) - x) / σ    (diffusion denoiser)

Both are vector fields over image space (3×32×32).

Theory: adversarially robust classifiers learn features aligned with the data
manifold; the diffusion score captures the same structure. Do the gradient and
score actually point in the same direction?

Outputs per run:
  - 4-row grid:  original | gradient (signed_gray) | score (signed_gray) | cos-sim map
  - Summary stats: per-image cosine similarity, Pearson r, mean_abs

Usage:
    python scripts/explore_gradient_score_correlation.py
    python scripts/explore_gradient_score_correlation.py \\
        --clf-ckpt <path> --edm-model cond-vp --sigma 0.018 0.1 0.5
"""

import argparse
import os
import sys
import math
import pickle
import importlib.util
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torchvision import datasets, transforms

# ── paths ──────────────────────────────────────────────────────────────────
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDM_REPO = '/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/edm'
sys.path.insert(0, REPO)
sys.path.insert(0, EDM_REPO)
import dnnlib  # noqa: E402
from robustness.datasets import CIFAR
from robustness import model_utils

CKPT_DIR = (
    '/groups/binxuwang/binxuwanglab/Harvard_Transfer/'
    'Datasets/EDM_datasets/edm_ckpts'
)
DATA_PATH = '/groups/binxuwang/binxuwanglab/Harvard_Transfer/Datasets'
STANDALONE_SCRIPT = os.path.join(REPO, 'scripts', 'train_cifar10_adv_standalone.py')

EDM_MODELS = {
    'uncond-ve': 'edm-cifar10-32x32-uncond-ve.pkl',
    'uncond-vp': 'edm-cifar10-32x32-uncond-vp.pkl',
    'cond-ve':   'edm-cifar10-32x32-cond-ve.pkl',
    'cond-vp':   'edm-cifar10-32x32-cond-vp.pkl',
}
CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

# L2 eps=0.5 on [0,1] → per-pixel sigma in EDM [-1,1] scale
SIGMA_ATK = 2 * 0.5 / math.sqrt(3 * 32 * 32)


# ── data ────────────────────────────────────────────────────────────────────

def pick_one_per_class(data_path, seed=0):
    tf = transforms.ToTensor()
    ds = datasets.CIFAR10(root=data_path, train=False, download=False, transform=tf)
    rng = np.random.default_rng(seed)
    by_class = [[] for _ in range(10)]
    for img, lbl in ds:
        by_class[lbl].append(img)
    imgs = [by_class[c][rng.integers(len(by_class[c]))] for c in range(10)]
    return torch.stack(imgs), torch.arange(10)


# ── classifier ──────────────────────────────────────────────────────────────

def load_classifier(ckpt_path, device):
    """Load adv-trained model (robustness lib or standalone format)."""
    raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if 'model' in raw and 'mean' in raw.get('model', {}):
        spec = importlib.util.spec_from_file_location('standalone', STANDALONE_SCRIPT)
        standalone = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(standalone)
        backbone = standalone.ResNet18()
        model = standalone.NormalizedModel(backbone, standalone.CIFAR_MEAN, standalone.CIFAR_STD)
        model.load_state_dict(raw['model'])
        epoch = raw.get('epoch', '?')
    else:
        ds = CIFAR(DATA_PATH)
        model, ckpt_out = model_utils.make_and_restore_model(
            arch='resnet18', dataset=ds, resume_path=ckpt_path)
        epoch = ckpt_out.get('epoch', '?') if ckpt_out else '?'
    print(f"  Loaded classifier epoch={epoch}")
    return model.to(device).eval()


def compute_clf_gradient(model, imgs_01, labels, device):
    """Returns d(logit[y])/d(x), shape (N,3,32,32), in [0,1] input space."""
    inp = imgs_01.to(device).requires_grad_(True)
    try:
        out = model(inp, with_image=False)
    except TypeError:
        out = model(inp)
    logits = out[0] if isinstance(out, tuple) else out
    scores = logits[range(len(labels)), labels.to(device)]
    scores.sum().backward()
    return inp.grad.detach().cpu()  # (N,3,32,32)


# ── EDM score ───────────────────────────────────────────────────────────────

def load_edm(name, device):
    pkl = os.path.join(CKPT_DIR, EDM_MODELS[name])
    with dnnlib.util.open_url(pkl) as f:
        net = pickle.load(f)['ema'].to(device)
    return net


def compute_edm_score(net, imgs_01, labels, sigma, device, add_noise=False, seed=0):
    """
    Score estimate: s = (D(x, σ) - x) / σ   (∝ ∇_x log p_σ(x))

    By default (add_noise=False): passes the CLEAN image to the denoiser with
    sigma as conditioning. This gives a deterministic score field at the clean
    image point — better for correlation analysis.

    If add_noise=True: adds Gaussian noise first (standard EDM inference).
    Shape: (N,3,32,32), EDM scale [-1,1].
    """
    x_edm = (imgs_01 * 2 - 1).to(device)   # [0,1] → [-1,1]

    if add_noise:
        torch.manual_seed(seed)
        noise   = torch.randn_like(x_edm) * sigma
        x_input = x_edm + noise
    else:
        x_input = x_edm   # clean image, sigma only as conditioning

    class_labels = None
    if net.label_dim:
        class_labels = torch.eye(net.label_dim, device=device)[labels.to(device)]

    sigma_t = torch.tensor([sigma], dtype=torch.float32, device=device)
    with torch.no_grad():
        x_denoised = net(x_input, sigma_t, class_labels)

    # Score: (D(x,σ) - x) / σ
    score_edm = (x_denoised - x_input) / sigma   # (N,3,32,32)

    # Noisy/denoised in [0,1] for display
    noisy_01    = ((x_input    + 1) / 2).clamp(0, 1).cpu()
    denoised_01 = ((x_denoised + 1) / 2).clamp(0, 1).cpu()

    return score_edm.cpu(), noisy_01, denoised_01


# ── correlation ─────────────────────────────────────────────────────────────

def cosine_sim(a, b):
    """Per-image cosine similarity. a,b: (N,C,H,W)"""
    a_flat = a.view(a.shape[0], -1)
    b_flat = b.view(b.shape[0], -1)
    return F.cosine_similarity(a_flat, b_flat, dim=1)  # (N,)


def pearson_r(a, b):
    """Per-image Pearson r over all pixels×channels. a,b: (N,C,H,W)"""
    a_flat = a.view(a.shape[0], -1).float()
    b_flat = b.view(b.shape[0], -1).float()
    a_c = a_flat - a_flat.mean(dim=1, keepdim=True)
    b_c = b_flat - b_flat.mean(dim=1, keepdim=True)
    num = (a_c * b_c).sum(dim=1)
    den = (a_c.norm(dim=1) * b_c.norm(dim=1)).clamp(min=1e-8)
    return num / den  # (N,)


def cosine_sim_spatial(a, b):
    """Per-pixel cosine similarity across channels. a,b: (N,C,H,W) → (N,H,W)"""
    # normalize across channel dim
    a_n = F.normalize(a, dim=1)
    b_n = F.normalize(b, dim=1)
    return (a_n * b_n).sum(dim=1)  # (N,H,W)


# ── visualization ───────────────────────────────────────────────────────────

def signed_gray(grad, pct=99):
    """Signed gradient → colorful image around 0.5 gray. Returns (H,W,3) in [0,1]."""
    p = torch.quantile(grad.abs(), pct / 100)
    g = (grad / (p + 1e-8)).clamp(-1, 1)
    return (0.5 + 0.5 * g).permute(1, 2, 0).numpy().clip(0, 1)


def make_figure(imgs_01, grads, scores, noisy_01, denoised_01, cos_sim_vals, r_vals,
                sigma, clf_name, edm_name):
    N = imgs_01.shape[0]
    n_rows = 5  # original | noisy | denoised | gradient | score | (row 5 = cos-sim map)
    n_rows = 6

    fig = plt.figure(figsize=(N * 1.1 + 0.5, n_rows * 1.1 + 1.0))
    gs = gridspec.GridSpec(n_rows, N, figure=fig, hspace=0.06, wspace=0.03,
                           top=0.91, bottom=0.06, left=0.08, right=0.99)

    row_labels = ['Original', f'Noisy\n(σ={sigma:.3f})', 'Denoised',
                  'Clf gradient', 'EDM score\n(D-x)/σ', 'Cos-sim map']

    # Compute spatial cosine similarity maps
    cos_maps = cosine_sim_spatial(grads, scores)  # (N,H,W) in [-1,1]

    for row_i, rlabel in enumerate(row_labels):
        for col_i in range(N):
            ax = fig.add_subplot(gs[row_i, col_i])
            if row_i == 0:
                img = imgs_01[col_i].permute(1, 2, 0).numpy()
                ax.imshow(img.clip(0, 1), interpolation='nearest')
            elif row_i == 1:
                img = noisy_01[col_i].permute(1, 2, 0).numpy()
                ax.imshow(img.clip(0, 1), interpolation='nearest')
            elif row_i == 2:
                img = denoised_01[col_i].permute(1, 2, 0).numpy()
                ax.imshow(img.clip(0, 1), interpolation='nearest')
            elif row_i == 3:
                ax.imshow(signed_gray(grads[col_i]), interpolation='nearest')
            elif row_i == 4:
                ax.imshow(signed_gray(scores[col_i]), interpolation='nearest')
            elif row_i == 5:
                cm = cos_maps[col_i].numpy()
                ax.imshow(cm, cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
                cs = cos_sim_vals[col_i].item()
                r  = r_vals[col_i].item()
                ax.set_xlabel(f'cos={cs:.2f}\nr={r:.2f}', fontsize=5.5, labelpad=1)

            ax.axis('off')
            if col_i == 0:
                ax.set_ylabel(rlabel, fontsize=6.5, rotation=90, labelpad=2, va='center')
            if row_i == 0:
                ax.set_title(CIFAR10_CLASSES[col_i], fontsize=7, pad=2)

    mean_cos = cos_sim_vals.mean().item()
    mean_r   = r_vals.mean().item()
    fig.suptitle(
        f"Gradient–Score Correlation  |  clf={clf_name}  edm={edm_name}  σ={sigma:.3f}\n"
        f"mean cosine sim={mean_cos:.3f}   mean Pearson r={mean_r:.3f}",
        fontsize=8.5, y=0.99
    )
    return fig


# ── main ────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--clf-ckpt', type=str,
        default='/groups/binxuwang/binxuwanglab/Harvard_Transfer/DL_Projects/'
                'adv_train_image_score_study/cifar10_resnet18_adv_l2_eps0.5/'
                '7c806226-faa0-41c9-8a62-dd167cc6e3e3/checkpoint.pt.best',
        help='Adversarially trained model checkpoint')
    p.add_argument('--edm-models', nargs='+', default=list(EDM_MODELS.keys()))
    p.add_argument('--sigma', type=float, nargs='+',
                   default=[SIGMA_ATK, 0.1, 0.5],
                   help='Noise sigma values to test (EDM [-1,1] scale)')
    p.add_argument('--out', type=str,
                   default='/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/figures')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


if __name__ == '__main__':
    args = get_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out, exist_ok=True)

    print("Loading CIFAR-10 val images...")
    imgs_01, labels = pick_one_per_class(DATA_PATH, seed=args.seed)

    print(f"Loading classifier: {args.clf_ckpt}")
    clf = load_classifier(args.clf_ckpt, device)
    clf_name = os.path.basename(os.path.dirname(args.clf_ckpt))
    if clf_name == '7c806226-faa0-41c9-8a62-dd167cc6e3e3':
        clf_name = 'resnet18_adv_l2_eps0p5_ep54'

    print("\nComputing classifier gradients...")
    grads = compute_clf_gradient(clf, imgs_01, labels, device)
    print(f"  grad: min={grads.min():.4f}  max={grads.max():.4f}  "
          f"mean_abs={grads.abs().mean():.4f}")

    print(f"\nSigma_atk = {SIGMA_ATK:.4f}  (L2 eps=0.5 on [0,1] images)")
    print("="*60)

    for edm_name in args.edm_models:
        print(f"\nEDM model: {edm_name}")
        net = load_edm(edm_name, device)

        for sigma in args.sigma:
            print(f"  sigma={sigma:.4f}")
            scores, noisy_01, denoised_01 = compute_edm_score(
                net, imgs_01, labels, sigma, device)

            # Align scales: convert grads to EDM scale (multiply by 2) for fair comparison
            grads_edm = grads * 2  # chain rule: x_edm = 2*x_01 - 1

            cos_vals = cosine_sim(grads_edm, scores)
            r_vals   = pearson_r(grads_edm, scores)

            print(f"    cosine sim: {cos_vals.numpy().round(3)}  mean={cos_vals.mean():.3f}")
            print(f"    Pearson r:  {r_vals.numpy().round(3)}   mean={r_vals.mean():.3f}")

            fig = make_figure(imgs_01, grads_edm, scores, noisy_01, denoised_01,
                              cos_vals, r_vals, sigma, clf_name, edm_name)
            sigma_str = f"{sigma:.4f}".replace('.', 'p')
            out_path = os.path.join(
                args.out,
                f'grad_score_corr_{edm_name.replace("-","_")}_sigma{sigma_str}.png')
            fig.savefig(out_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"    Saved → {out_path}")

    print("\nDone.")
