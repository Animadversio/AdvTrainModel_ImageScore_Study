"""
Neural predictivity of the DINOv2 PAG variants: D2 across layers and variants.

Reads the RidgeCV layer-sweep outputs written by
Closed-loop-visual-insilico/scripts/neural_regression_massprod_dinov2_PAG.py
and produces:

  figures/pag_neural_D2_by_layer.{png,pdf}   line plots, D2 vs block depth
  figures/pag_neural_D2_delta_bars.{png,pdf} bars, delta-D2 vs base backbone
  tables/pag_neural_best_layer.csv           optimal layer per model x method

Colour assignment follows the job each variable does:
  - the eps ladder is a magnitude    -> single-hue ordinal blue ramp
  - the three objectives are identity -> categorical slots 1-3
  - the pretrained backbone is a reference, not a category -> dashed dark ink
  - delta-vs-base is a polarity      -> diverging blue/red about a gray zero
All palettes were checked with the dataviz validator (categorical all-pairs and
ordinal ramp both pass on the light surface).

Usage (needs the pred_meta pickles, ~240MB each):
    python scripts/plot_pag_neural_predictivity.py
"""

import os
import sys
import argparse
import pickle as pkl
from os.path import join

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt

sys.path.append("/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/Closed-loop-visual-insilico")
from core.data_utils import load_from_hdf5, extract_neural_data_dict_2025apr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = ("/groups/binxuwang/binxuwanglab/Harvard_Transfer/DL_Projects/"
           "VVS_Accentuation/Encoding_models")
H5ROOT = "/n/holylabs/LABS/alvarez_lab/Lab/VVS_Accentuation/Ephys_Data"

BASE = "dinov2_vitb14_reg"
EPS_LADDER = [  # (model, label, eps)  -- fixed objective, varying radius
    (f"{BASE}__pag_feat-only_eps1p5_50k", "ε=1.5", 1.5),
    (f"{BASE}__pag_feat-only_eps3_20k",   "ε=3",   3.0),
    (f"{BASE}__pag_feat-only_eps6_20k",   "ε=6",   6.0),
    (f"{BASE}__pag_feat-only_eps9_20k",   "ε=9",   9.0),
]
OBJECTIVES = [  # fixed radius, varying objective
    (f"{BASE}__pag_feat-only_eps1p5_50k", "feat-only"),
    (f"{BASE}__pag_feat-at_eps1p5_50k",   "feat-at"),
    (f"{BASE}__pag_ce-at_eps1p5_50k",     "ce-at"),
]
METHODS = [("pca750", "PCA-750"),
           ("cls_token", "CLS token"),
           ("avgpool_space_token", "patch avg")]

# --- palette (validated; see module docstring) -------------------------------
RAMP_BLUE = ["#86b6ef", "#5598e7", "#2a78d6", "#184f95"]   # ordinal, light->dark
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a"]            # slots 1-3
INK, INK_SOFT, GRID = "#0b0b0b", "#52514e", "#e3e2df"
POS, NEG, ZERO = "#2a78d6", "#e34948", "#8a8985"


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--subject", default="red_20250428-20250430")
    p.add_argument("--h5", default="red_20250428-20250430_vvs-encodingstimuli_z1_rw100-400.h5")
    p.add_argument("--subdir", default="model_outputs_pca4all")
    p.add_argument("--reliability", type=float, default=0.5,
                   help="Threshold for the by-layer line plots")
    p.add_argument("--reliability-panels", type=float, nargs="+", default=[0.3, 0.5, 0.7],
                   help="Thresholds shown as separate panels in the bar figure")
    return p.parse_args()


def load_d2(subject, subdir, model):
    path = join(RESULTS, subject, subdir,
                f"{subject}_{model}_sweep_regressors_layers_pred_meta.pkl")
    return pkl.load(open(path, "rb"))["D2_per_unit_test_dict"]


def block_index(layer):
    return int(layer.replace(".blocks.NestedTensorBlock", ""))


def layer_profile(d2, method, mask):
    """mean test D2 over masked channels, per block, for one reduction method."""
    prof = {}
    for (layer, dimred), _regressor in d2:
        if dimred != method:
            continue
        prof[block_index(layer)] = np.nanmean(d2[((layer, dimred), "RidgeCV")][mask])
    idx = sorted(prof)
    return np.array(idx), np.array([prof[i] for i in idx])


def best_pca_per_channel(d2):
    """Per channel, the best D2 over pca* layers -- what the yaml export selects."""
    keys = [k for k in d2 if "pca" in k[0][1]]
    return np.max(np.stack([d2[k] for k in keys]), axis=0)


def style_axes(ax):
    ax.set_facecolor("#fcfcfb")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, labelsize=8, length=3)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)


def fig_by_layer(d2_all, mask, thresh, n_chan, outstem):
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.8), sharex=True, sharey="row")
    rows = [("Adversarial radius  (objective fixed: feat-only)", EPS_LADDER, RAMP_BLUE),
            ("Training objective  (radius fixed: ε=1.5)", OBJECTIVES, CATEGORICAL)]

    for r, (row_title, series, colors) in enumerate(rows):
        for c, (method, method_label) in enumerate(METHODS):
            ax = axes[r, c]
            style_axes(ax)

            x0, y0 = layer_profile(d2_all[BASE], method, mask)
            ax.plot(x0, y0, ls=(0, (4, 2.5)), lw=2, color=INK_SOFT,
                    zorder=2, label="pretrained (base)")

            for (model, label, *_), col in zip(series, colors):
                x, y = layer_profile(d2_all[model], method, mask)
                ax.plot(x, y, lw=2, color=col, zorder=3, label=label,
                        solid_capstyle="round")
                b = int(np.argmax(y))
                ax.plot(x[b], y[b], "o", ms=8, color=col, zorder=4,
                        mec="#fcfcfb", mew=2)          # 2px surface ring

            # No end-of-line labels: the series converge on the right and the
            # labels collide. Identity comes from the legend plus the exported
            # best-layer table (the relief rule's table-view option).
            if r == 0:
                ax.set_title(method_label, fontsize=10, color=INK, pad=8)
            if r == 1:
                ax.set_xlabel("DINOv2 block", fontsize=9, color=INK_SOFT)
            if c == 0:
                ax.set_ylabel("test $D^2$", fontsize=9, color=INK_SOFT)
            ax.set_xticks(range(0, 12, 2))
            ax.set_xlim(-0.4, 11.4)

    for r, (row_title, _series, _colors) in enumerate(rows):
        axes[r, 0].legend(fontsize=7.5, frameon=False, loc="lower right",
                          labelcolor=INK_SOFT, handlelength=1.8)
        pos = axes[r, 0].get_position()
        fig.text(0.004, (pos.y0 + pos.y1) / 2, row_title, rotation=90,
                 fontsize=9.5, color=INK, ha="left", va="center")
    fig.suptitle(f"Neural predictivity across depth — DINOv2 PAG variants\n"
                 f"red {args.subject.split('_')[1]} · reliability > {thresh} "
                 f"(N={n_chan} channels) · marker = best block",
                 fontsize=11.5, color=INK, y=1.005)
    fig.tight_layout(rect=[0.028, 0, 1, 1])   # room for the rotated row titles
    for ext in ("png", "pdf"):
        fig.savefig(f"{outstem}.{ext}", dpi=200, bbox_inches="tight",
                    facecolor="#fcfcfb")
    print(f"Saved {outstem}.png/.pdf")
    plt.close(fig)


def fig_delta_bars(d2_all, rel, thresholds, outstem):
    models = [m for m, _l, *_ in EPS_LADDER] + [m for m, _l in OBJECTIVES[1:]]
    labels = [l for _m, l, *_ in EPS_LADDER] + [l for _m, l in OBJECTIVES[1:]]
    labels = [f"feat-only\n{l}" for l in labels[:4]] + \
             [f"{l}\nε=1.5" for l in labels[4:]]

    fig, axes = plt.subplots(1, len(thresholds), figsize=(12.4, 3.9), sharey=True)
    for ax, thr in zip(np.atleast_1d(axes), thresholds):
        style_axes(ax)
        mask = rel > thr
        base = best_pca_per_channel(d2_all[BASE])[mask]
        deltas, wins = [], []
        for m in models:
            d = best_pca_per_channel(d2_all[m])[mask] - base
            deltas.append(d.mean())
            wins.append((d > 0).mean() * 100)
        cols = [POS if d > 0 else NEG for d in deltas]
        xs = np.arange(len(models))
        # 2px surface gap between adjacent bars via width < pitch
        ax.bar(xs, deltas, width=0.74, color=cols, zorder=3)
        ax.axhline(0, color=ZERO, lw=1.2, zorder=4)
        for x, d, w in zip(xs, deltas, wins):
            va = "bottom" if d > 0 else "top"
            off = 0.0006 if d > 0 else -0.0006
            ax.text(x, d + off, f"{w:.0f}%", ha="center", va=va,
                    fontsize=7.5, color=INK_SOFT)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=7.5, color=INK_SOFT)
        ax.set_title(f"reliability > {thr}  (N={mask.sum()})",
                     fontsize=9.5, color=INK, pad=6)
        ax.margins(y=0.18)   # headroom so the % labels clear the frame
    np.atleast_1d(axes)[0].set_ylabel("Δ test $D^2$  vs pretrained", fontsize=9,
                                      color=INK_SOFT)
    fig.suptitle("Change in neural predictivity vs the pretrained backbone\n"
                 "best pca layer per channel · label = % of channels beating base",
                 fontsize=11.5, color=INK, y=1.04)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{outstem}.{ext}", dpi=200, bbox_inches="tight",
                    facecolor="#fcfcfb")
    print(f"Saved {outstem}.png/.pdf")
    plt.close(fig)


def table_best_layer(d2_all, mask, out_csv):
    rows = []
    ordered = [(BASE, "pretrained")] + \
              [(m, l) for m, l, *_ in EPS_LADDER] + \
              [(m, l) for m, l in OBJECTIVES[1:]]
    for model, label in ordered:
        rec = {"model": label}
        for method, mlabel in METHODS:
            x, y = layer_profile(d2_all[model], method, mask)
            b = int(np.argmax(y))
            rec[f"{mlabel} best block"] = f"B{x[b]}"
            rec[f"{mlabel} D2"] = round(float(y[b]), 4)
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"\nOptimal layer per model x reduction method\n")
    print(df.to_string(index=False))
    print(f"\nSaved {out_csv}")
    return df


if __name__ == "__main__":
    args = get_args()
    os.makedirs(join(REPO, "figures"), exist_ok=True)
    os.makedirs(join(REPO, "tables"), exist_ok=True)

    rel = extract_neural_data_dict_2025apr(
        load_from_hdf5(join(H5ROOT, args.h5)))["reliability"]
    all_models = [BASE] + [m for m, _l, *_ in EPS_LADDER] + [m for m, _l in OBJECTIVES]
    d2_all = {m: load_d2(args.subject, args.subdir, m) for m in dict.fromkeys(all_models)}

    mask = rel > args.reliability
    print(f"{mask.sum()} channels with reliability > {args.reliability}")

    fig_by_layer(d2_all, mask, args.reliability, int(mask.sum()),
                 join(REPO, "figures", "pag_neural_D2_by_layer"))
    fig_delta_bars(d2_all, rel, args.reliability_panels,
                   join(REPO, "figures", "pag_neural_D2_delta_bars"))
    table_best_layer(d2_all, mask, join(REPO, "tables", "pag_neural_best_layer.csv"))
