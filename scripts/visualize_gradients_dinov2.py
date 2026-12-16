"""
Visualize input gradients for DINOv2 PAG models.

For each of 10 ImageNet classes, computes d(log p_y)/d(x) and shows
the gradient magnitude as a heatmap alongside the input image.

Usage:
  python visualize_gradients_dinov2.py \\
      --checkpoint /path/to/checkpoint_0020000.pt \\
      --input_type val \\        # 'val' or 'noise'
      --output figures/grad_feat-only_val.png

  # Pretrained (no checkpoint, vanilla DINOv2):
  python visualize_gradients_dinov2.py \\
      --checkpoint pretrained \\
      --input_type val \\
      --output figures/grad_pretrained_val.png
"""

import os, sys, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import numpy as np
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype']  = 42
import matplotlib.pyplot as plt
from PIL import Image

# ── Paths ─────────────────────────────────────────────────────────────────────
STORE        = "/groups/binxuwang/binxuwanglab/Harvard_Transfer"
HUB_DIR      = f"{STORE}/torch_cache/hub"
DINOV2_REPO  = f"{HUB_DIR}/facebookresearch_dinov2_main"
CKPT_B14R    = f"{HUB_DIR}/checkpoints/dinov2_vitb14_reg4_pretrain.pth"
CACHE_4L     = f"{HUB_DIR}/checkpoints/dinov2_vitb14_reg4_linear4_head.pth"
IMAGENET_VAL = f"{STORE}/Datasets/imagenet-valid/valid"
IMAGENET_TXT = f"{STORE}/Datasets/imagenet-valid/val.txt"

# 10 visually distinct ImageNet classes (label_idx, human name, example filename prefix)
CLASSES = [
    (207,  "golden retriever"),
    (281,  "tabby cat"),
    (388,  "giant panda"),
    (130,  "flamingo"),
    (340,  "zebra"),
    (309,  "monarch butterfly"),
    (970,  "coral reef"),
    (850,  "teddy bear"),
    (404,  "airliner"),
    (491,  "chain saw"),
]

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1)
_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1)

def norm(x, device):
    return (x - _MEAN.to(device)) / _STD.to(device)

def get_4layer_feat(model, xn):
    feats = model.get_intermediate_layers(xn, n=4, return_class_token=True)
    return torch.cat([feats[0][1], feats[1][1], feats[2][1], feats[3][1],
                      feats[3][0].mean(dim=1)], dim=1)

def load_model(checkpoint_path, device):
    sys.path.insert(0, DINOV2_REPO)
    os.environ['TORCH_HOME'] = f"{STORE}/torch_cache"
    from dinov2.models.vision_transformer import vit_base

    backbone = vit_base(patch_size=14, img_size=518, num_register_tokens=4,
                        block_chunks=0, init_values=1e-5)
    backbone.load_state_dict(
        torch.load(CKPT_B14R, map_location='cpu', weights_only=False), strict=True)

    if checkpoint_path != 'pretrained':
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        sd   = {k.replace('module.',''): v for k, v in ckpt['student'].items()}
        backbone.load_state_dict(sd, strict=True)

    backbone = backbone.to(device).eval()

    head = nn.Linear(3840, 1000)
    head.load_state_dict(
        torch.load(CACHE_4L, map_location='cpu', weights_only=False), strict=True)
    head = head.to(device).eval()
    return backbone, head

def get_val_image_for_class(label_idx, transform):
    """Return first val image with the given label index."""
    with open(IMAGENET_TXT) as f:
        entries = [l.split() for l in f]
    for fname, lbl in entries:
        if int(lbl) == label_idx:
            path = os.path.join(IMAGENET_VAL, fname)
            img = Image.open(path).convert('RGB')
            return transform(img)
    raise ValueError(f"No val image found for class {label_idx}")

def compute_gradient(model, head, img_tensor, label, device):
    """
    img_tensor: [3, H, W] in [0,1].
    Returns: gradient magnitude [H, W] (L2 norm over channels).
    """
    x = img_tensor.unsqueeze(0).to(device).requires_grad_(True)
    xn = norm(x, device)
    logits = head(get_4layer_feat(model, xn))
    score  = logits[0, label]
    score.backward()
    grad = x.grad[0]  # [3, H, W]
    # L2 norm over channels → [H, W]
    mag = grad.pow(2).sum(0).sqrt()
    return mag.detach().cpu()

def make_figure(backbone, head, input_type, device, title):
    val_transform = T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
    ])

    n = len(CLASSES)
    fig, axes = plt.subplots(n, 2, figsize=(5, 2.6 * n))
    fig.suptitle(title, fontsize=13, fontweight='bold')

    for row, (label_idx, class_name) in enumerate(CLASSES):
        if input_type == 'val':
            img = get_val_image_for_class(label_idx, val_transform)
        else:  # noise
            img = torch.rand(3, 224, 224)

        grad_mag = compute_gradient(backbone, head, img, label_idx, device)

        # ── Left: input image ────────────────────────────────────────────────
        ax_img = axes[row, 0]
        ax_img.imshow(img.permute(1,2,0).numpy().clip(0,1))
        ax_img.set_ylabel(class_name, fontsize=8, rotation=0, labelpad=70,
                          va='center')
        ax_img.axis('off')
        if row == 0:
            ax_img.set_title('input', fontsize=9)

        # ── Right: gradient magnitude heatmap ────────────────────────────────
        ax_grad = axes[row, 1]
        g = grad_mag.numpy()
        # Percentile clipping for better contrast
        vmax = np.percentile(g, 99)
        ax_grad.imshow(g, cmap='hot', vmin=0, vmax=vmax)
        ax_grad.axis('off')
        if row == 0:
            ax_grad.set_title('|∇ log p(y|x)|', fontsize=9)

    plt.tight_layout()
    return fig

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True,
                   help='Path to .pt checkpoint, or "pretrained" for vanilla DINOv2')
    p.add_argument('--input_type', choices=['val', 'noise'], default='val')
    p.add_argument('--output', required=True, help='Output figure path (.png or .pdf)')
    p.add_argument('--title', default=None)
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading model from: {args.checkpoint}")
    backbone, head = load_model(args.checkpoint, device)

    if args.title is None:
        ckpt_name = os.path.basename(os.path.dirname(args.checkpoint)) \
                    if args.checkpoint != 'pretrained' else 'pretrained'
        step_str  = os.path.basename(args.checkpoint).replace('checkpoint_','').replace('.pt','') \
                    if args.checkpoint != 'pretrained' else ''
        args.title = f"{ckpt_name}  step={step_str}  input={args.input_type}"

    print(f"Generating figure: {args.title}")
    fig = make_figure(backbone, head, args.input_type, device, args.title)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches='tight')
    print(f"Saved: {args.output}")

if __name__ == '__main__':
    main()
