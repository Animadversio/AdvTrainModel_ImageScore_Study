"""
How hard is it to drive each PAG variant to a target response?

Reads the optimization traces written by prj_control_fa/run.py (one jsonl row
per generated image) and answers two questions per channel:

  left  -- did the optimiser reach the target? (achieved vs target level)
  right -- how many steps did it need? (log scale, capped at total_steps)

Target level is an ordered magnitude, so it gets a single-hue ordinal ramp
(validated). Model identity lives on the x axis, not in colour.

Usage:
    python scripts/plot_pag_accentuation_convergence.py
"""

import os
import json
import glob
import argparse
from os.path import join

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACC = ("/groups/binxuwang/binxuwanglab/Harvard_Transfer/DL_Projects/"
       "VVS_Accentuation/accentuation_outputs")
BASE = "dinov2_vitb14_reg"
ROW_ORDER = [
    (BASE, "pretrained"),
    (f"{BASE}__pag_feat-only_eps1p5_50k", "feat-only\nε=1.5"),
    (f"{BASE}__pag_feat-at_eps1p5_50k", "feat-at\nε=1.5"),
    (f"{BASE}__pag_ce-at_eps1p5_50k", "ce-at\nε=1.5"),
    (f"{BASE}__pag_feat-only_eps3_20k", "feat-only\nε=3"),
    (f"{BASE}__pag_feat-only_eps6_20k", "feat-only\nε=6"),
    (f"{BASE}__pag_feat-only_eps9_20k", "feat-only\nε=9"),
]
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]  # ordinal by level
INK, INK_SOFT, GRID, WARN = "#0b0b0b", "#52514e", "#e3e2df", "#e34948"


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="_6k", help="Run-tag suffix on the output folders")
    p.add_argument("--channels", type=int, nargs="+", default=[9, 15])
    return p.parse_args()


def load_traces(tag):
    rows = []
    for f in glob.glob(join(ACC, f"*_accentuation{tag}", "optimization_trace.jsonl")):
        with open(f) as fh:
            rows += [json.loads(l) for l in fh if l.strip()]
    return pd.DataFrame(rows)


def style(ax):
    ax.set_facecolor("#fcfcfb")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, labelsize=8, length=3)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    args = get_args()
    df = load_traces(args.tag)
    if df.empty:
        raise SystemExit(f"No traces found for tag {args.tag!r} under {ACC}")

    fig, axes = plt.subplots(len(args.channels), 2,
                             figsize=(13.5, 4.3 * len(args.channels)), squeeze=False)
    models = [m for m, _ in ROW_ORDER]
    labels = [l for _, l in ROW_ORDER]
    xs = np.arange(len(models))

    for r, ch in enumerate(args.channels):
        sub = df[df.unit_id == ch]
        levels = sorted(sub.target_level.unique())
        w = 0.74 / len(levels)

        ax = axes[r][0]; style(ax)
        for li, lv in enumerate(levels):
            vals, tgts = [], []
            for m in models:
                q = sub[(sub.model_name == m) & (np.isclose(sub.target_level, lv))]
                vals.append(q.achieved.iloc[0] if len(q) else np.nan)
                tgts.append(lv)
            off = (li - (len(levels) - 1) / 2) * w
            ax.bar(xs + off, vals, width=w * 0.92, color=RAMP[li], zorder=3,
                   label=f"{lv:+.1f}")
            ax.hlines(lv, xs[0] - 0.5, xs[-1] + 0.5, color=INK_SOFT,
                      lw=0.8, ls=(0, (3, 3)), zorder=4)
            for x, v in zip(xs + off, vals):
                if not np.isnan(v) and abs(v - lv) > 0.05:
                    ax.plot(x, v, marker="v", ms=5, color=WARN, zorder=5)
        ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7.5, color=INK_SOFT)
        ax.set_ylabel("achieved response", fontsize=9, color=INK_SOFT)
        ax.set_title(f"Ch{ch} — achieved vs target  "
                     f"(dashed = target, ▾ = missed by >0.05)",
                     fontsize=9.5, color=INK, pad=6)
        ax.legend(title="target level", fontsize=7, title_fontsize=7.5,
                  frameon=False, labelcolor=INK_SOFT, ncol=5, loc="upper left")

        ax = axes[r][1]; style(ax)
        cap = int(sub.total_steps.max())
        for li, lv in enumerate(levels):
            steps = []
            for m in models:
                q = sub[(sub.model_name == m) & (np.isclose(sub.target_level, lv))]
                steps.append(q.n_steps.iloc[0] if len(q) else np.nan)
            off = (li - (len(levels) - 1) / 2) * w
            ax.bar(xs + off, steps, width=w * 0.92, color=RAMP[li], zorder=3)
            for x, s in zip(xs + off, steps):
                if not np.isnan(s) and s >= cap:
                    ax.plot(x, s * 1.14, marker="v", ms=5, color=WARN, zorder=5)
        ax.axhline(cap, color=WARN, lw=1, ls=(0, (3, 3)), zorder=4)
        ax.text(len(models) - 0.55, cap * 1.05, f"budget {cap}", fontsize=7,
                color=WARN, ha="right", va="bottom")
        ax.set_yscale("log")
        ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7.5, color=INK_SOFT)
        ax.set_ylabel("optimisation steps used", fontsize=9, color=INK_SOFT)
        ax.set_title(f"Ch{ch} — cost to reach the target  (▾ = hit the budget)",
                     fontsize=9.5, color=INK, pad=6)

    fig.suptitle("Accentuation convergence across DINOv2 PAG variants — "
                 f"{int(df.total_steps.max())}-step budget",
                 fontsize=12, color=INK, y=1.005)
    fig.tight_layout()
    stem = join(REPO, "figures", f"pag_accentuation_convergence{args.tag}")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=190, bbox_inches="tight", facecolor="#fcfcfb")
    print(f"Saved {stem}.png/.pdf")

    out = join(REPO, "tables", f"pag_accentuation_convergence{args.tag}.csv")
    df.sort_values(["unit_id", "model_name", "target_level"]).to_csv(out, index=False)
    print(f"Saved {out}")

    print("\nTop-level attainment (highest target per channel):")
    for ch in args.channels:
        sub = df[df.unit_id == ch]
        top = sub.target_level.max()
        print(f"\n  Ch{ch}  target {top:+.2f}")
        for m, l in ROW_ORDER:
            q = sub[(sub.model_name == m) & (np.isclose(sub.target_level, top))]
            if len(q):
                q = q.iloc[0]
                frac = q.achieved / top * 100
                print(f"    {l.replace(chr(10), ' '):<20} achieved {q.achieved:+6.2f} "
                      f"({frac:5.1f}% of target)  steps {int(q.n_steps):>5}"
                      f"{'  [BUDGET]' if not q.early_stopped else ''}")


if __name__ == "__main__":
    main()
