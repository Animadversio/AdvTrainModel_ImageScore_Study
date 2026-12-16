"""
Accentuation level sweeps for one channel, across the DINOv2 PAG variants.

Rows = model (pretrained backbone first, then the PAG variants); columns = the
target response level, low -> high. The leftmost column is the seed image, so
each row reads as "this model's trajectory away from the same starting point".

The images carry the information, so no colour encoding is applied to them --
text sits in ink tokens and the achieved score is printed under every panel
(the level is the *target*; the score is what the encoding model actually
predicts for the generated image).

Usage:
    python scripts/plot_pag_accentuation_grid.py --channel 9
"""

import os
import re
import glob
import argparse
from os.path import join

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACC = ("/groups/binxuwang/binxuwanglab/Harvard_Transfer/DL_Projects/"
       "VVS_Accentuation/accentuation_outputs")
STIM = "/n/holylabs/LABS/alvarez_lab/Lab/VVS_Accentuation/Stimuli"
SUBJECT = "red_20250428-20250430"
BASE = "dinov2_vitb14_reg"

ROW_ORDER = [
    (BASE,                                    "pretrained"),
    (f"{BASE}__pag_feat-only_eps1p5_50k",     "feat-only  ε=1.5"),
    (f"{BASE}__pag_feat-at_eps1p5_50k",       "feat-at    ε=1.5"),
    (f"{BASE}__pag_ce-at_eps1p5_50k",         "ce-at      ε=1.5"),
    (f"{BASE}__pag_feat-only_eps3_20k",       "feat-only  ε=3"),
    (f"{BASE}__pag_feat-only_eps6_20k",       "feat-only  ε=6"),
    (f"{BASE}__pag_feat-only_eps9_20k",       "feat-only  ε=9"),
]
INK, INK_SOFT = "#0b0b0b", "#52514e"
FNAME_RE = re.compile(
    r"(.+?)_RidgeCV_unit_(\d+)_img_(\d+)_level_([-\d\.]+)_score_([-\d\.]+)\.png")


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--channel", type=int, default=9)
    p.add_argument("--seed-image", default="shared1000/shared0575_nsd43157.png")
    p.add_argument("--img-id", type=int, default=0)
    p.add_argument("--tag", default="", help="Run-tag suffix on the output folders")
    return p.parse_args()


def collect(channel, tag=""):
    """{model: [(level, score, path), ...] sorted by level}"""
    out = {}
    for model, _label in ROW_ORDER:
        folder = join(ACC, f"{SUBJECT}_{model}_Ch{channel}_accentuation{tag}")
        rows = []
        for f in glob.glob(join(folder, "*.png")):
            m = FNAME_RE.match(os.path.basename(f))
            if m and int(m.group(2)) == channel:
                rows.append((float(m.group(4)), float(m.group(5)), f))
        out[model] = sorted(rows)
    return out


def main():
    args = get_args()
    data = collect(args.channel, args.tag)
    missing = [m for m, r in data.items() if not r]
    if missing:
        print(f"WARNING: no images for {missing}")
    n_levels = max(len(r) for r in data.values())
    n_rows = len(ROW_ORDER)

    seed = np.array(Image.open(join(STIM, args.seed_image)).convert("RGB"))

    cell = 1.75
    fig, axes = plt.subplots(n_rows, n_levels + 1,
                             figsize=(cell * (n_levels + 1) + 1.6, cell * n_rows + 0.9),
                             squeeze=False)
    for r, (model, label) in enumerate(ROW_ORDER):
        ax = axes[r][0]
        ax.imshow(seed)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#c9c8c4")
        ax.set_ylabel(label, fontsize=8.5, color=INK, rotation=0,
                      ha="right", va="center", labelpad=8, family="monospace")
        if r == 0:
            ax.set_title("seed", fontsize=9, color=INK, pad=6)

        for c in range(n_levels):
            ax = axes[r][c + 1]
            ax.axis("off")
            if c >= len(data[model]):
                continue
            level, score, path = data[model][c]
            ax.imshow(np.array(Image.open(path).convert("RGB")))
            ax.text(0.5, -0.045, f"{score:+.2f}", transform=ax.transAxes,
                    ha="center", va="top", fontsize=7.5, color=INK_SOFT)
            if r == 0:
                ax.set_title(f"level {level:+.1f}", fontsize=9, color=INK, pad=6)

    fig.suptitle(
        f"Feature accentuation — {SUBJECT}  channel {args.channel}\n"
        f"rows: adversarial finetuning variant · columns: target response level "
        f"· number under each panel = achieved predicted response",
        fontsize=11.5, color=INK, y=1.0)
    fig.tight_layout()
    stem = join(REPO, "figures", f"pag_accentuation_Ch{args.channel}{args.tag}")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=170, bbox_inches="tight", facecolor="#fcfcfb")
    print(f"Saved {stem}.png/.pdf")
    plt.close(fig)

    print(f"\nlevels covered (channel {args.channel}):")
    for model, label in ROW_ORDER:
        lv = ", ".join(f"{l:+.2f}->{s:+.2f}" for l, s, _ in data[model])
        print(f"  {label:<20} {lv}")


if __name__ == "__main__":
    main()
