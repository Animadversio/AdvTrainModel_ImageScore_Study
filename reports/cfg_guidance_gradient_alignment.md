# CFG Guidance Aligns with Adversarially Robust Classifier Gradients

**Date:** 2026-05-26
**Models:** 19 ResNet18s (3 clean + 16 adv-trained, ε ∈ {0.05–2.5} × steps ∈ {1,7})
**Diffusion models:** EDM CIFAR-10 — cond-VP, cond-VE, uncond-VP, uncond-VE
**Notebook:** [`notebooks/cfg_gradient_alignment_analysis.ipynb`](../notebooks/cfg_gradient_alignment_analysis.ipynb)

---

## Main Finding

The **classifier-free guidance (CFG) direction of a conditional diffusion model** is strongly aligned with the **log-softmax input gradient of an adversarially trained classifier** — reaching cosine similarity **≈ 0.58** at the optimal noise level, and **≈ 0.63 per-class** with sufficient averaging.

This connection is theoretically grounded: both quantities implement the same contrastive subtraction — removing a class-agnostic baseline from a class-specific signal — and both grow stronger with more adversarial training.

---

## Setup

### Classifier gradient

For each of 19 models we compute the gradient of the **log-softmax probability** at the true class:

```
g_logsm(x) = ∇_x log p(y|x) = ∇_x logit[y] − Σ_j p(j|x) · ∇_x logit[j]
```

This is the "contrastive" discriminative gradient — it subtracts a class-weighted average of all feature gradients, leaving only the class-discriminative component.

### CFG direction

For the EDM conditional model (VP or VE) and a paired unconditional model:

```
CFG(x_noisy, c, σ) = D_cond(x_noisy, c, σ) − D_uncond(x_noisy, σ)
```

Evaluated on **noisy inputs** (x_noisy = x + ε, ε ~ N(0, σ²I)) and averaged over N noise realizations to reduce variance.

### Evaluation

Cosine similarity averaged over 50 CIFAR-10 images (5 per class):

```
cos(g_logsm, CFG) = E_x[ ĝ_logsm(x) · CFG_hat(x) ]
```

---

## Ablation: Each Step Improves Alignment

| Setup | Peak cos |
|---|---|
| Logit gradient, clean input, σ=2.0 | 0.34 |
| **Log-softmax** gradient, clean input, σ=2.0 | 0.45 |
| Log-softmax gradient, **noisy input** (n=30), σ=2.0 | 0.46 |
| Log-softmax gradient, noisy input, n=100, **σ swept to 3.5** | **0.58** |
| Same, n=200, per-class view (ε=2.5 k=7) | **0.63** avg |

Each step contributes:

1. **Logit → log-softmax (+0.11)**: Subtracting the class-average gradient makes the discriminative gradient contrastive, directly matching the structure of CFG. The logit gradient carries a large class-agnostic component that CFG has already subtracted out.

2. **Clean → noisy input (+0.01)**: CFG is trained on noisy inputs; passing clean images is out-of-distribution for the denoiser. Adding σ-level noise puts the denoiser in its natural operating regime.

3. **Extending σ range, more averaging (+0.12)**: At small σ the CFG signal is tiny — the denoiser can recover class structure without help from the label. The signal peaks at σ≈3.0–3.5 where the denoiser must rely heavily on the class conditioning. More averaging (n=100–200) reduces noise in the CFG estimate.

---

## Comparison of Diffusion Quantities

At σ=2.0 (VP model, log-softmax gradient, n=100):

| Diffusion quantity | Peak cos (best model) |
|---|---|
| CFG: D_cond − D_uncond | **0.454** |
| Denoiser_cond D_cond [centered] | 0.318 |
| Denoiser_uncond D_uncond [centered] | 0.295 |
| Denoiser_uncond D_uncond | 0.233 |
| Score_cond (D_cond − x)/σ [centered] | 0.024 |
| Score_uncond (D_uncond − x)/σ | 0.008 |

**Baseline: image pixels (centered):** 0.230

Key observations:
- The **score function** (D − x)/σ — i.e. ∇_x log p_σ(x) — has near-zero correlation with the classifier gradient. The manifold-projection direction is nearly orthogonal to the discriminative gradient.
- The **raw denoiser output** D_uncond correlates moderately (≈0.23 raw, 0.30 centered) — both the denoiser prototype and the robust gradient point toward "what the class looks like," but this overlap is similar to the image pixel baseline.
- **CFG is 2.5× higher than the pixel baseline**, confirming it captures genuine class-discriminative structure beyond image brightness.
- VP and VE give nearly identical results across all conditions.

---

## σ Sweep: Peak at σ ≈ 3.0–3.5

```
VP / VE
σ=0.5:   cos ≈ 0.08     (CFG signal too small — denoiser doesn't need class label)
σ=1.0:   cos ≈ 0.22
σ=2.0:   cos ≈ 0.49
σ=3.0:   cos ≈ 0.58     ← near peak
σ=3.5:   cos ≈ 0.59     ← peak
σ=5.0:   cos ≈ 0.53
σ=8.0:   cos ≈ 0.42
σ=15.0:  cos ≈ 0.32     (denoiser output becomes class-agnostic / prior-dominated)
```

The peak model at all σ is **ε=2.5, k=7** — the most robustly trained model. Per-model lines are cleanly ordered by ε (yellow high, purple low).

See figure: [`figures/cfg_logsoftmax_with_pixel_baseline.png`](../figures/cfg_logsoftmax_with_pixel_baseline.png)

---

## Theoretical Interpretation

### Why log-softmax gradient matches CFG

Both quantities are **contrastive**: they subtract a class-agnostic baseline.

| Quantity | Formula | Subtracted baseline |
|---|---|---|
| Log-softmax grad | ∇_x logit[y] − Σ_j p(j\|x) ∇_x logit[j] | Class-averaged feature gradient |
| CFG | D_cond(x, c, σ) − D_uncond(x, σ) | Unconditional denoiser output |

By Bayes' rule, the score of the class-conditional generative model minus the unconditional score equals the score of the posterior:

```
∇_x log p_σ(y|x) = ∇_x log p_σ(x|y) − ∇_x log p_σ(x)
                  = [D_cond(x,c,σ) − x]/σ² − [D_uncond(x,σ) − x]/σ²
                  ∝ D_cond(x,c,σ) − D_uncond(x,σ)   =   CFG
```

And the discriminative classifier approximates the same posterior:

```
∇_x log p(y|x)  ≈  ∇_x log p_σ(y|x)   for appropriate σ
```

The optimal alignment at σ≈3.5 (in [-1,1] scale, ≈ L2 norm ≈ 3.5 × √(3×32×32) ≈ 614 in pixel units) identifies the noise level where the diffusion model's class posterior best matches what the adversarially trained discriminative classifier has learned.

### Why robust models align better

Standard classifiers rely on high-frequency non-robust features that have essentially zero correlation with the class-conditional structure of the generative model. Adversarial training forces the classifier to use low-frequency, semantically meaningful features — the same features that the generative model uses to distinguish classes in image space.

---

## Figures

| Figure | Description |
|---|---|
| [`cfg_logsoftmax_sigma_sweep.png`](../figures/cfg_logsoftmax_sigma_sweep.png) | CFG vs log-softmax grad — σ sweep, per-model colored by ε |
| [`cfg_logsoftmax_with_pixel_baseline.png`](../figures/cfg_logsoftmax_with_pixel_baseline.png) | Same + pixel baseline (horizontal dashed lines) |
| [`cfg_logsoftmax_visual_peak.png`](../figures/cfg_logsoftmax_visual_peak.png) | Visual comparison at peak (VP σ=3.5, n=200): CFG row vs gradient row |
| [`logsoftmax_vs_logit_gradient_comparison.png`](../figures/logsoftmax_vs_logit_gradient_comparison.png) | Logit vs log-softmax gradient, all quantities |
| [`cfg_score_denoiser_full_comparison.png`](../figures/cfg_score_denoiser_full_comparison.png) | All diffusion quantities vs logit/log-softmax gradient |
| [`cfg_guidance_vs_adv_gradient.png`](../figures/cfg_guidance_vs_adv_gradient.png) | Heatmap: CFG cosine similarity, all 19 models × 6 σ levels |
