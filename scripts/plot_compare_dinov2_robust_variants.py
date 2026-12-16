"""
Summarize scripts/compare_dinov2_robust_variants.py: one CSV + three figures.

    python scripts/plot_compare_dinov2_robust_variants.py
"""
import os
import glob
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STORE = "/groups/binxuwang/binxuwanglab/Harvard_Transfer"
RESULTS = f"{STORE}/DL_Projects/adv_train_image_score_study/dinov2_compare_jacob"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L2_PER_LINF = np.sqrt(3 * 224 * 224) / 255          # L2 norm of a full L-inf r/255 corner, per unit r

C_OURS, C_JACOB, C_PRE = "#2a6fbb", "#d1495b", "#333333"
OBJ_MARK = {"feat-only": "o", "feat-at": "s", "ce-at": "^"}


def load():
    df = pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(f"{RESULTS}/*.json"))])
    df["l2_equiv"] = np.where(df.norm == "linf", df.radius * L2_PER_LINF, df.radius)
    df = df.sort_values(["family", "objective", "steps", "radius"]).reset_index(drop=True)
    return df


def ladders(df):
    ours = df[(df.family == "ours") & (df.objective == "feat-only") & (df.steps == 20000)].sort_values("radius")
    jac = df[(df.family == "jacob") & (df.steps == 5000)].sort_values("radius")
    pre = df[df.family == "pretrained"].iloc[0]
    return ours, jac, pre


def fig_tradeoff(df):
    ours, jac, pre = ladders(df)
    ours50 = df[(df.family == "ours") & (df.steps == 50000)]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.2), sharex=True)
    cols = [("adv_linf_1", "L∞ 1/255"), ("adv_linf_4", "L∞ 4/255"), ("adv_l2_1.5", "L2 ε=1.5"), ("adv_l2_6", "L2 ε=6")]
    for row, (xk, xl) in enumerate([("clean_head4", "clean top-1, Meta 4-layer head"),
                                    ("clean_knn", "clean top-1, k-NN on CLS (head-free)")]):
        for ax, (yk, yl) in zip(axes[row], cols):
            ax.plot(ours[xk], ours[yk], "-o", c=C_OURS, label="ours: L2, CLS-MSE, 20k (ε ladder)")
            ax.plot(jac[xk], jac[yk], "-D", c=C_JACOB, label="Jacob: L∞, all-token MSE, 5k (radius ladder)")
            for _, r in ours.iterrows():
                ax.annotate(f"{r.radius:g}", (r[xk], r[yk]), textcoords="offset points", xytext=(4, 4), fontsize=7, color=C_OURS)
            for _, r in jac.iterrows():
                ax.annotate(f"{r.radius:g}/255", (r[xk], r[yk]), textcoords="offset points", xytext=(4, -10), fontsize=7, color=C_JACOB)
            for _, r in ours50.iterrows():
                ax.scatter(r[xk], r[yk], marker=OBJ_MARK[r.objective], s=90, facecolors="none", edgecolors=C_OURS, linewidths=1.8,
                           label=f"ours: {r.objective}, ε=1.5, 50k")
            ax.scatter(pre[xk], pre[yk], marker="*", s=160, c=C_PRE, label="original DINOv2", zorder=5)
            ax.set_title(f"robust acc under {yl}", fontsize=10)
            ax.grid(alpha=0.3)
            if row == 1:
                ax.set_xlabel(xl)
        axes[row][0].set_ylabel(f"robust top-1 (PGD-10, head4)\n[x: {xl}]", fontsize=9)
    axes[0][0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Clean vs robust accuracy, same images / head / attacks for both families", y=0.995)
    fig.tight_layout()
    save(fig, "dinov2_compare_jacob_tradeoff")


def fig_radius(df):
    ours, jac, pre = ladders(df)
    panels = [("clean_head4", "clean top-1 (Meta head4)", False), ("clean_knn", "clean top-1 (k-NN)", False),
              ("cls_cos_teacher", "CLS cosine to original", False), ("token_mse_teacher", "all-token MSE to original", False),
              ("featadv_linf_rel_dist", "token distortion under L∞ 4/255\nfeature attack (÷ token var)", True),
              ("featadv_l2_rel_dist", "token distortion under L2 ε=6\nfeature attack (÷ token var)", True),
              ("grad_norm", "input-gradient norm", True), ("grad_freq_centroid", "gradient freq. centroid (cyc/px)", False)]
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.6), sharex=True)
    for ax, (k, lab, logy) in zip(axes.ravel(), panels):
        ax.plot(ours.l2_equiv, ours[k], "-o", c=C_OURS, label="ours: L2, CLS-MSE, 20k")
        ax.plot(jac.l2_equiv, jac[k], "-D", c=C_JACOB, label="Jacob: L∞, all-token MSE, 5k")
        ax.axhline(pre[k], c=C_PRE, ls="--", lw=1, label="original DINOv2")
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_title(lab, fontsize=10)
        ax.grid(alpha=0.3, which="both")
    for ax in axes[1]:
        ax.set_xlabel("training radius, L2 units (L∞ r/255 → 1.52·r)")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Effect of training radius (L∞ radii mapped to the L2 norm of the cube corner)", y=0.995)
    fig.tight_layout()
    save(fig, "dinov2_compare_jacob_radius")


def fig_steps(df):
    j8 = df[(df.family == "jacob") & (df.radius == 8)].sort_values("steps")
    pre = df[df.family == "pretrained"].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for k, lab in [("clean_head4", "Meta head4"), ("clean_head1", "Meta head1"), ("clean_knn", "k-NN")]:
        axes[0].plot(j8.steps, j8[k], "-o", label=lab)
    axes[0].set_title("clean top-1")
    for k, lab in [("adv_linf_1", "L∞ 1/255"), ("adv_linf_4", "L∞ 4/255"), ("adv_linf_8", "L∞ 8/255"), ("adv_l2_3", "L2 3"), ("adv_l2_6", "L2 6")]:
        axes[1].plot(j8.steps, j8[k], "-o", label=lab)
    axes[1].set_title("robust top-1 (PGD-10, head4)")
    axes[2].plot(j8.steps, j8.cls_cos_teacher, "-o", label="CLS cos to original")
    axes[2].plot(j8.steps, j8.featadv_linf_cls_cos, "-o", label="CLS cos, clean vs L∞ 4/255 feature attack")
    axes[2].axhline(pre.featadv_linf_cls_cos, c=C_PRE, ls="--", lw=1, label="original, under the same attack")
    axes[2].set_title("feature fidelity and stability")
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlabel("fine-tuning updates"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    fig.suptitle("Jacob's L∞ 8/255 run across training updates", y=1.0)
    fig.tight_layout()
    save(fig, "dinov2_compare_jacob_at8_steps")


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(REPO, "figures", f"{name}.{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    df = load()
    front = ["tag", "family", "objective", "norm", "radius", "l2_equiv", "steps"]
    cols = front + [c for c in df.columns if c not in front and c != "ckpt"]
    df[cols].to_csv(os.path.join(REPO, "tables", "dinov2_compare_jacob.csv"), index=False, float_format="%.4f")
    show = ["tag", "l2_equiv", "clean_head4", "clean_knn", "cls_cos_teacher", "adv_linf_1", "adv_linf_4", "adv_linf_8",
            "adv_l2_1.5", "adv_l2_3", "adv_l2_6", "adv_l2_12", "featadv_linf_cls_cos", "featadv_l2_cls_cos", "grad_norm", "grad_freq_centroid"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(df[show].to_string(index=False))
    fig_tradeoff(df); fig_radius(df); fig_steps(df)


if __name__ == "__main__":
    main()
