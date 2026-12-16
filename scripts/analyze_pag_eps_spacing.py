"""
Is the DINOv2 PAG eps sweep sampled where it matters?

"PAG-ness" is supposed to be a graded axis controlled by the adversarial radius
eps. This asks whether the models we actually trained {0 (pretrained), 1.5, 3,
6, 9, 18} tile that axis evenly, or whether they bunch up / leave gaps.

Metric: input gradients d(CLS . random_fixed_direction)/dx on a common set of
ImageNet val images, compared *between adjacent models*.
  - high cos between neighbours  -> redundant sampling, the axis barely moved
  - low  cos between neighbours  -> a gap; intermediate eps would be informative

Also reports per-model gradient statistics (norm, spatial-frequency centroid,
cross-image cosine) so degeneration at large eps is visible separately from
genuine PAG structure.

Run on a GPU node:
    python scripts/analyze_pag_eps_spacing.py --n-images 32
"""

import os
import sys
import json
import argparse

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

STORE = "/groups/binxuwang/binxuwanglab/Harvard_Transfer"
OUT = f"{STORE}/DL_Projects/adv_train_image_score_study"
HUB = f"{STORE}/torch_cache/hub"
REGISTRY = f"{OUT}/dinov2_pag_registry.json"
IMAGENET_VAL = f"{STORE}/Datasets/imagenet-valid/valid"
IMAGENET_TXT = f"{STORE}/Datasets/imagenet-valid/val.txt"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-images", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=20000,
                   help="Only compare models trained with this schedule length, so "
                        "the ladder is not confounded by anneal budget")
    p.add_argument("--out-json", default=os.path.join(REPO, "tables", "pag_eps_spacing.json"))
    return p.parse_args()


def load_images(n, device):
    with open(IMAGENET_TXT) as f:
        fnames = [line.split()[0] for line in f][:5000]
    rng = np.random.RandomState(0)
    picks = [fnames[i] for i in rng.choice(len(fnames), n, replace=False)]
    tf = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
                    T.CenterCrop(224), T.ToTensor()])
    imgs = [tf(Image.open(os.path.join(IMAGENET_VAL, f)).convert("RGB")) for f in picks]
    return torch.stack(imgs).to(device)


def build_model(ckpt, device):
    """Stock hub DINOv2; ckpt=None -> pretrained weights."""
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg")
    if ckpt is not None:
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["student"]
        model.load_state_dict(sd, strict=True)
    return model.eval().to(device).requires_grad_(False)


def input_gradients(model, imgs, direction, batch_size):
    """d(CLS . direction)/d(pixels), a model-agnostic scalar readout.

    Using one fixed random direction in CLS space (shared across models) keeps
    the objective identical for every model, so differences in the gradient are
    attributable to the backbone rather than to a different readout.
    """
    grads = []
    mean, std = MEAN.to(imgs.device), STD.to(imgs.device)
    for i in range(0, len(imgs), batch_size):
        x = imgs[i:i + batch_size].clone().requires_grad_(True)
        cls = model.forward_features((x - mean) / std)["x_norm_clstoken"]
        (cls @ direction).sum().backward()
        grads.append(x.grad.detach().clone())
    return torch.cat(grads)


def radial_freq_centroid(g):
    """Mean |FFT|-weighted radial frequency of each gradient map (cycles/px).

    Perceptually aligned gradients are low-frequency and object-shaped;
    non-robust gradients are high-frequency noise, so this separates them
    without any human judgement of the images.
    """
    gg = g.mean(1)                                    # (N, H, W), grey
    spec = torch.fft.fftshift(torch.fft.fft2(gg)).abs()
    H, W = gg.shape[-2:]
    fy = torch.fft.fftshift(torch.fft.fftfreq(H, device=g.device))
    fx = torch.fft.fftshift(torch.fft.fftfreq(W, device=g.device))
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    w = spec / spec.sum(dim=(-2, -1), keepdim=True)
    return (w * r).sum(dim=(-2, -1))


def flat_unit(g):
    v = g.flatten(1)
    return v / v.norm(dim=1, keepdim=True).clamp(min=1e-12)


def main():
    args = get_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)

    registry = json.load(open(REGISTRY))["models"]
    # pretrained first, then the feat-only eps ladder (fixed objective), then
    # eps=18 which lives outside the registry but is the degeneration endpoint
    ladder = [("pretrained", 0.0, None)]
    for tag, e in registry.items():
        if e["objective"] == "feat-only" and e["total_steps"] == args.steps:
            ladder.append((tag, e["eps"], e["ckpt"]))
    if args.steps == 20000:  # degeneration endpoint, deliberately out of registry
        ladder.append(("pag_feat-only_eps18_20k", 18.0,
                       f"{OUT}/dinov2_pag_feat-only_l2eps18_pgd5_20ksteps/checkpoint.latest.pt"))
    ladder.sort(key=lambda t: t[1])

    print(f"device={device}  n_images={args.n_images}")
    print("eps ladder: " + ", ".join(f"{e:g}" for _, e, _ in ladder), flush=True)

    imgs = load_images(args.n_images, device)
    direction = F.normalize(torch.randn(768, device=device), dim=0)

    stats, grads_unit = [], {}
    for tag, eps, ckpt in ladder:
        model = build_model(ckpt, device)
        g = input_gradients(model, imgs, direction, args.batch_size)
        gu = flat_unit(g)
        grads_unit[tag] = gu.cpu()
        cross = (gu @ gu.T)
        n = len(gu)
        cross_off = (cross.sum() - cross.diag().sum()) / (n * (n - 1))
        stats.append(dict(
            tag=tag, eps=eps,
            grad_norm=g.flatten(1).norm(dim=1).mean().item(),
            freq_centroid=radial_freq_centroid(g).mean().item(),
            cross_image_cos=cross_off.item(),
        ))
        print(f"  eps={eps:<5g} |g|={stats[-1]['grad_norm']:.4g}  "
              f"freq={stats[-1]['freq_centroid']:.4f}  "
              f"cross_img_cos={stats[-1]['cross_image_cos']:+.4f}", flush=True)
        del model
        torch.cuda.empty_cache()

    print("\nAdjacent-model gradient similarity (per-image cos, mean +- sd):")
    print(f"{'transition':>22}  {'d(eps)':>7}  {'cos':>16}  {'cos per unit eps':>16}")
    adjacency = []
    for (ta, a, _), (tb, b, _) in zip(ladder[:-1], ladder[1:]):
        cs = (grads_unit[ta] * grads_unit[tb]).sum(1)
        d_eps = b - a
        row = dict(eps_lo=a, eps_hi=b, d_eps=d_eps,
                   cos_mean=cs.mean().item(), cos_std=cs.std().item(),
                   dissimilarity_per_eps=(1 - cs.mean().item()) / d_eps)
        adjacency.append(row)
        print(f"{a:>9g} -> {b:<9g}  {d_eps:>7g}  "
              f"{row['cos_mean']:>7.4f} +- {row['cos_std']:.4f}  "
              f"{row['dissimilarity_per_eps']:>16.4f}")

    json.dump(dict(stats=stats, adjacency=adjacency,
                   n_images=args.n_images, seed=args.seed),
              open(args.out_json, "w"), indent=2)
    print(f"\nSaved -> {args.out_json}")


if __name__ == "__main__":
    main()
