# DINOv2 PAG Fine-tuning — Results & Notes

## Setup

Adversarial fine-tuning of DINOv2 ViT-B/14 + reg4 on ImageNet-1K to produce
Perceptually Aligned Gradients (PAG), analogous to CLIPAG (Roy et al., WACV 2024).

**Architecture:**
- Student backbone: DINOv2 ViT-B/14 + reg4 (86.6M params, fine-tuned with LLRD=0.75)
- Frozen teacher: same pretrained DINOv2 (eval, no_grad)
- Frozen head: 4-layer linear probe (3840 → 1000, pretrained by DINOv2 authors)

**Training recipe (matching CLIPAG):**

| Param | Value |
|-------|-------|
| Attack norm | L2 |
| ε (train & eval) | 1.5 |
| PGD steps (train) | 5 |
| PGD steps (eval) | 20 |
| LR | 2e-5 (peak) → 1e-7 (min) |
| Warmup | 2K steps |
| Total steps | 50K |
| Batch size | 64 (1× H100) |
| Weight decay | 1e-4 |
| Optimizer | AdamW |
| Dataset | ImageNet-1.2M train |

**vs CLIPAG:** same ε=1.5 L2, same PGD-5, same LR/WD. Key difference: CLIPAG trains CLIP
on image-text contrastive loss; we train DINOv2 on vision-only objectives with frozen head.

---

## Three Objectives

| Name | Loss | Description |
|------|------|-------------|
| `feat-only` | MSE(CLS_adv, CLS_teacher) | Pure PAG — direct CLIPAG analog |
| `feat-at` | CE(adv) + MSE(CLS_adv, CLS_teacher) | PAG + adversarial robustness |
| `ce-at` | CE(adv) | Standard AdvTrain baseline (no feat loss) |

---

## Final Results (50K steps)

| Model | nat acc | adv acc (L2 PGD-20 ε=1.5) | cls_cos |
|-------|---------|---------------------------|---------|
| pretrained DINOv2 | ~84.2% | 0% | 1.000 |
| **feat-only** | **83.0%** | 58.2% | **0.936** |
| **feat-at** | 81.9% | 65.0% | 0.885 |
| **ce-at** | 80.9% | **65.5%** | 0.782 |

**Key findings:**
- `feat-only` best preserves nat acc (-1.2%) and feature alignment (cos=0.936)
- `feat-at` best balance: only -0.5% adv vs ce-at, +0.10 cls_cos
- `ce-at` max robustness but lowest feature alignment (0.782)
- All converge by ~10K steps; remaining 40K steps only marginal improvement

---

## Checkpoints

All saved to `$STORE/DL_Projects/adv_train_image_score_study/`:

```
dinov2_pag_feat-only_l2eps1p5_pgd5_50ksteps/
dinov2_pag_feat-at_l2eps1p5_pgd5_50ksteps/
dinov2_pag_ce-at_l2eps1p5_pgd5_50ksteps/
```

Each contains: `checkpoint_{step:07d}.pt`, `checkpoint.latest.pt`, `checkpoint.best.pt`, `args.json`, `tb/`

---

## Gradient Visualization

Input gradients of the classification logit show PAG quality:
- `pretrained`: diffuse, noisy, block artifacts (no alignment)
- `feat-only` / `feat-at`: semantically structured, object-focused
- `ce-at`: cleaner than pretrained but less semantically sharp than feat-only

Figures: `figures/grad_dinov2_pag_val_latest.png`, `figures/grad_dinov2_pag_noise_latest.png`

---

## Gradient Ascent Image Synthesis

Using `feat-at` model, gradient ascent from gray/noise init synthesizes recognizable
class-specific images at >99% confidence in 300 steps.

**Best recipe:**
- 300 steps, lr=0.02
- Noise init
- Spatial jitter ±16px + additive noise σ=0.02 per step
- Post-step noise σ=0.01
- Random crop 0.9 + Gaussian blur σ≈0.5–1.0
- TV weight=1e-4, L2 weight=1e-4 (toward 0.5 gray)

Figures: `figures/synth_featat_*.png`, `figures/synth_noise_sweep_tabby_cat.png`
Notebook: `notebooks/dinov2_gradient_visualization.ipynb`

---

## Relation to Closed-loop Visual Insilico Repo

The 10 models used in `Closed-loop-visual-insilico` (`neural_regress/regress_eval_lib.py`):

| Model | Type |
|-------|------|
| `dinov2_vitb14_reg` | DINOv2 ViT-B/14 + registers (our base model) |
| `clipag_vitb32` | CLIPAG robust CLIP ViT-B/32 |
| `siglip2_vitb16` | SigLIP2 ViT-B/16 |
| `radio_v2.5-b` | RADIO v2.5-B ViT-B/16 |
| `resnet50_robust` | ResNet-50 L∞ ε=8/255 robust |
| `resnet50_clip` | ResNet-50 CLIP visual |
| `resnet50_dino` | ResNet-50 DINO self-supervised |
| `resnet50` | ResNet-50 standard supervised |
| `regnety_640` | RegNetY-640M (timm) |
| `AlexNet_training_seed_01` | AlexNet BrainScore |

Our `feat-only` / `feat-at` / `ce-at` DINOv2 PAG models are natural additions —
they share the same base architecture as `dinov2_vitb14_reg` but with varying
degrees of adversarial robustification and PAG alignment, enabling direct comparison.

---

## Scripts & Figures

| File | Purpose |
|------|---------|
| `scripts/adv_finetune_dinov2_imagenet.py` | Main training script |
| `bash/adv_finetune_dinov2.sh` | SLURM array launcher (3 runs) |
| `reports/dinov2_pag_training_plan.md` | Original training plan |
| `figures/dinov2_pag_training_curves_full.png` | Full 50K training trajectories |
| `figures/grad_dinov2_pag_val_latest.png` | Input gradient comparison (val images) |
| `figures/grad_dinov2_pag_noise_latest.png` | Input gradient comparison (noise) |
| `figures/synth_comparison_pretrained_vs_featat.png` | Synthesis comparison |
| `notebooks/dinov2_gradient_visualization.ipynb` | Gradient viz + synthesis notebook |
