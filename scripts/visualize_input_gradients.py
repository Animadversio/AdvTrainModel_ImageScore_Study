"""
Visualize input gradients (saliency maps) for one validation image per CIFAR-10 class.

For each image, computes d(logit[true_class]) / d(input) and displays
as a 2x5 grid alongside the original images.

Usage:
    python scripts/visualize_input_gradients.py \
        --ckpt /path/to/checkpoint.pt.best \
        --out  figures/grad_vis_epoch50.png

    # With specific data path or experiment label
    python scripts/visualize_input_gradients.py \
        --ckpt $STORE_DIR/DL_Projects/adv_train_image_score_study/cifar10_resnet18_adv_l2_eps0.5/<uuid>/checkpoint.pt.best \
        --out figures/grad_vis_best.png \
        --label "ResNet18 L2 eps=0.5 (best)"
"""

import argparse
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torchvision import datasets, transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robustness.datasets import CIFAR
from robustness import model_utils

STANDALONE_SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'scripts', 'train_cifar10_adv_standalone.py')

CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

DATA_PATH = '/groups/binxuwang/binxuwanglab/Harvard_Transfer/Datasets'


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt',  type=str, required=True,
                   help='Path to checkpoint .pt file')
    p.add_argument('--data',  type=str, default=DATA_PATH)
    p.add_argument('--out',   type=str, default=None,
                   help='Output figure path (default: alongside checkpoint)')
    p.add_argument('--label', type=str, default=None,
                   help='Title label for the figure')
    p.add_argument('--seed',  type=int, default=0)
    p.add_argument('--upsample', type=int, default=6,
                   help='Upsample factor for tiny CIFAR images in display')
    p.add_argument('--smooth', type=int, default=1,
                   help='Number of noised copies to average gradients over (SmoothGrad). '
                        '1 = no smoothing (default). Noise std = smooth-eps * input range.')
    p.add_argument('--smooth-eps', type=float, default=0.05,
                   help='Noise std for SmoothGrad (fraction of [0,1] range, default 0.05)')
    p.add_argument('--norm', type=str, default='signed_gray',
                   choices=['rgb_abs', 'gray', 'signed_gray'],
                   help='Gradient normalization mode: '
                        'rgb_abs = abs(grad) clipped at 99th pct (default); '
                        'gray = L2 norm across channels (grayscale); '
                        'signed_gray = 0.5 + signed grad, shows pos/neg as warm/cool colors')
    return p.parse_args()


def pick_one_per_class(data_path, seed=0):
    """Return one val image per class (10 total), as tensors in [0,1]."""
    tf = transforms.ToTensor()
    val_set = datasets.CIFAR10(data_path, train=False, transform=tf, download=False)
    rng = np.random.default_rng(seed)

    by_class = {c: [] for c in range(10)}
    for img, label in val_set:
        by_class[label].append(img)

    imgs, labels = [], []
    for c in range(10):
        idx = rng.integers(len(by_class[c]))
        imgs.append(by_class[c][idx])
        labels.append(c)

    return torch.stack(imgs), torch.tensor(labels)   # (10, 3, 32, 32), (10,)


def compute_input_gradients(model, imgs, labels, n_smooth=1, noise_std=0.05):
    """
    Returns d(logit[label]) / d(input) for each image.
    If n_smooth > 1, averages gradients over n_smooth copies with Gaussian noise
    of std=noise_std added to the input (SmoothGrad).
    Shape: (10, 3, 32, 32)
    """
    model.eval()
    tgt = labels.cuda()
    grad_acc = None

    for _ in range(n_smooth):
        if n_smooth > 1:
            noise = torch.randn_like(imgs) * noise_std
            inp = (imgs + noise).clamp(0, 1).cuda().requires_grad_(True)
        else:
            inp = imgs.cuda().requires_grad_(True)

        # Forward — handles both robustness AttackerModel (with_image=False)
        # and standalone NormalizedModel (plain forward)
        try:
            output = model(inp, with_image=False)
        except TypeError:
            output = model(inp)
        logits = output[0] if isinstance(output, tuple) else output

        # Gradient of correct-class logit w.r.t. input
        scores = logits[range(len(tgt)), tgt]
        scores.sum().backward()

        g = inp.grad.detach().cpu()
        grad_acc = g if grad_acc is None else grad_acc + g

    return grad_acc / n_smooth  # (10, 3, 32, 32)


def normalize_grad_for_display(grad, mode='rgb_abs'):
    """
    Normalize gradient for visualization.

    Modes:
      rgb_abs    : abs(grad), per-image 99th-pct clip, RGB color (default)
      gray       : L2 norm across channels → grayscale replicated to RGB
      signed_gray: 0.5 + signed grad scaled by 99th-pct of abs, so positive
                   gradients go warm (>0.5) and negative go cool (<0.5), colorful

    Returns list of (H, W, 3) float32 arrays in [0, 1].
    """
    imgs_out = []
    for i in range(grad.shape[0]):
        g = grad[i]  # (3, H, W)

        if mode == 'rgb_abs':
            g = g.abs()
            p99 = torch.quantile(g, 0.99)
            g = (g / (p99 + 1e-8)).clamp(0, 1)
            imgs_out.append(g.permute(1, 2, 0).numpy())

        elif mode == 'gray':
            # L2 norm across color channels → single-channel magnitude
            mag = g.norm(dim=0, keepdim=True)  # (1, H, W)
            p99 = torch.quantile(mag, 0.99)
            mag = (mag / (p99 + 1e-8)).clamp(0, 1)
            mag_rgb = mag.repeat(3, 1, 1)  # replicate to RGB for imshow
            imgs_out.append(mag_rgb.permute(1, 2, 0).numpy())

        elif mode == 'signed_gray':
            # Scale by 99th percentile of absolute value, then add to 0.5 gray
            # Positive grad → above 0.5 (warm), negative → below 0.5 (cool)
            p99 = torch.quantile(g.abs(), 0.99)
            g_scaled = g / (p99 + 1e-8)          # signed, ~[-1, 1]
            g_disp = (0.5 + 0.5 * g_scaled).clamp(0, 1)  # [0, 1]
            imgs_out.append(g_disp.permute(1, 2, 0).numpy())

        else:
            raise ValueError(f"Unknown norm mode: {mode}")

    return imgs_out  # list of (H, W, 3) in [0,1]


def make_grid_figure(orig_imgs, grad_imgs, labels, label=None, upsample=6):
    """
    Two rows of 5: top row = original images, bottom row = gradient maps.
    """
    H, W = 32 * upsample, 32 * upsample

    fig = plt.figure(figsize=(5 * 2.2, 2 * 2.4 + 0.6))
    if label:
        fig.suptitle(label, fontsize=11, y=1.01)

    gs = gridspec.GridSpec(2, 5, figure=fig, hspace=0.35, wspace=0.08)

    def prep_orig(t):
        # t: (3, 32, 32) in [0,1]
        img = t.permute(1, 2, 0).numpy()
        # upsample via repeat
        img = np.repeat(np.repeat(img, upsample, axis=0), upsample, axis=1)
        return img.clip(0, 1)

    def prep_grad(arr):
        # arr: (32, 32, 3) in [0,1]
        arr = np.repeat(np.repeat(arr, upsample, axis=0), upsample, axis=1)
        return arr

    for col in range(5):
        # --- top row: originals (first 5 classes) ---
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(prep_orig(orig_imgs[col]))
        ax.set_title(CIFAR10_CLASSES[labels[col]], fontsize=8)
        ax.axis('off')

        # --- bottom row: gradients (first 5 classes) ---
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(prep_grad(grad_imgs[col]), cmap='hot' if False else None)
        ax.axis('off')

    # Second block: classes 5-9 — append as second figure? No: do 2 rows × 10 cols instead
    # Actually let's do 4 rows: orig 0-4, grad 0-4, orig 5-9, grad 5-9
    fig.clear()

    gs = gridspec.GridSpec(4, 5, figure=fig, hspace=0.3, wspace=0.08,
                           top=0.93, bottom=0.02)
    if label:
        fig.suptitle(label, fontsize=11)

    row_labels = ['Input', 'Gradient', 'Input', 'Gradient']
    for row_block in range(2):           # 0 = classes 0-4, 1 = classes 5-9
        for col in range(5):
            cls_idx = row_block * 5 + col

            # Original
            ax = fig.add_subplot(gs[row_block * 2, col])
            ax.imshow(prep_orig(orig_imgs[cls_idx]))
            ax.set_title(CIFAR10_CLASSES[labels[cls_idx]], fontsize=7.5)
            if col == 0:
                ax.set_ylabel('Input', fontsize=7, rotation=90, labelpad=2)
            ax.axis('off')

            # Gradient
            ax = fig.add_subplot(gs[row_block * 2 + 1, col])
            ax.imshow(prep_grad(grad_imgs[cls_idx]))
            if col == 0:
                ax.set_ylabel('|Grad|', fontsize=7, rotation=90, labelpad=2)
            ax.axis('off')

    return fig


def load_model(ckpt_path):
    """Load model from either robustness-library or standalone checkpoint format.

    Returns (model_on_cuda, epoch).
    """
    if not (ckpt_path and os.path.isfile(ckpt_path)):
        # No checkpoint — load robustness random init
        ds = CIFAR(DATA_PATH)
        model, _ = model_utils.make_and_restore_model(arch='resnet18', dataset=ds)
        return model.cuda().eval(), 'random'

    raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    epoch = raw.get('epoch', '?')

    # Detect format by key presence
    if 'model' in raw and 'mean' in raw.get('model', {}):
        # Standalone format: state_dict saved from NormalizedModel
        import importlib.util
        spec = importlib.util.spec_from_file_location('standalone', STANDALONE_SCRIPT)
        standalone = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(standalone)

        backbone = standalone.ResNet18()
        model = standalone.NormalizedModel(backbone, standalone.CIFAR_MEAN, standalone.CIFAR_STD)
        model.load_state_dict(raw['model'])
        print(f"=> loaded standalone checkpoint '{ckpt_path}' (epoch {epoch})")
    else:
        # Robustness library format
        ds = CIFAR(DATA_PATH)
        model, ckpt_out = model_utils.make_and_restore_model(
            arch='resnet18', dataset=ds, resume_path=ckpt_path)
        epoch = ckpt_out.get('epoch', epoch) if ckpt_out else epoch

    return model.cuda().eval(), epoch


def main():
    args = get_args()
    torch.manual_seed(args.seed)

    # Output path
    if args.out is None:
        base = os.path.splitext(args.ckpt)[0]
        args.out = base + '_input_grad.png'
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    print(f"Checkpoint : {args.ckpt}")
    print(f"Output     : {args.out}")

    # Load model — support both robustness lib and standalone checkpoint formats
    model, epoch = load_model(args.ckpt)
    print(f"Loaded epoch {epoch}")

    # Get one image per class
    imgs, labels = pick_one_per_class(args.data, seed=args.seed)
    print(f"Val images: {imgs.shape}  labels: {labels.tolist()}")

    # Compute gradients (optionally smoothed)
    if args.smooth > 1:
        print(f"SmoothGrad: n={args.smooth}  noise_std={args.smooth_eps}")
    grads = compute_input_gradients(model, imgs, labels,
                                    n_smooth=args.smooth, noise_std=args.smooth_eps)
    print(f"Gradients: min={grads.min():.4f}  max={grads.max():.4f}  "
          f"mean_abs={grads.abs().mean():.4f}")

    # Normalize for display
    grad_imgs = normalize_grad_for_display(grads, mode=args.norm)

    # Build label
    smooth_str = f" smooth×{args.smooth}(σ={args.smooth_eps})" if args.smooth > 1 else ""
    label = args.label or f"ResNet18 CIFAR-10 | epoch={epoch} | d(logit)/d(input) [{args.norm}{smooth_str}]"

    # Plot
    fig = make_grid_figure(imgs, grad_imgs, labels.tolist(),
                           label=label, upsample=args.upsample)
    fig.savefig(args.out, dpi=150, bbox_inches='tight')
    print(f"Saved → {args.out}")


if __name__ == '__main__':
    main()
