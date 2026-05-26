# Gradient Geometry and Transfer Across Adversarially Trained Models

**Date:** 2026-05-26
**Models:** 19 ResNet18s trained on CIFAR-10 — 3 clean baselines + 16 adversarially trained (ε ∈ {0.05,0.1,0.25,0.5,1.0,1.5,2.0,2.5} × steps ∈ {1,7})
**Analysis notebook:** [`notebooks/gradient_transfer_analysis.ipynb`](../notebooks/gradient_transfer_analysis.ipynb)

---

## 1. Setup

For each model we compute the input gradient of the true-class logit on 50 held-out CIFAR-10 images (5 per class):

```
g_i(x) = ∇_x logit[y](x)
```

All analysis uses the 50-image batch: mean cosine similarity averaged over individual images.

**Gradient norm summary:**

| Group | ‖g‖ (mean) |
|---|---|
| std (ε=0) | ~38.5 |
| ε=0.05 | ~14.5 |
| ε=0.25 | ~7.3 |
| ε=0.5 | ~4.2 |
| ε=1.0 | ~1.9 |
| ε=1.5 | ~1.15 |
| ε=2.5 k=7 | 0.39 |

Gradient norms span ~100× from clean to heavily robust models. This has direct consequences for transfer asymmetry (Section 3).

---

## 2. Gradient Direction Geometry

### 2.1 Cosine similarity structure

The (19×19) matrix of per-image mean cosine similarities shows strong block structure:

- **Within std:** mean cos ≈ 0.19 (moderate — different random seeds learn different directions)
- **Low adv (ε ≤ 0.1):** mean within-group cos ≈ 0.33
- **Mid adv (ε = 0.25–0.5):** mean ≈ 0.62
- **High adv (ε = 1.0–1.5):** mean ≈ 0.71
- **Very high adv (ε = 2.0–2.5):** mean ≈ 0.55 (slight drop — large ε with k=1 diverges)
- **Cross std↔high-adv:** mean cos ≈ 0.007 — nearly orthogonal

The cosine similarity matrix has a dominant top eigenvalue (6.7) and the top-2 eigenvectors capture 48% of total variance, confirming gradient direction space is effectively low-dimensional.

### 2.2 MDS embedding

Using `1 − cos` as a dissimilarity metric, 2D MDS reveals:

- The 3 std models cluster together and are isolated from all adv-trained models
- Adv-trained models form a smooth trajectory in MDS space as ε increases
- k=7 models (stronger attack) lie consistently further from the std cluster than k=1 at the same ε
- The trajectory is approximately linear in MDS space — gradient direction shifts monotonically with ε

See figure: [`figures/gradient_geometry_mds_pca.png`](../figures/gradient_geometry_mds_pca.png)

### 2.3 Convergence toward a robust attractor

As ε increases, gradient directions converge toward the high-ε k=7 direction:

| Model | cos to ε=2.5 k7 reference |
|---|---|
| std | ~0.006 |
| ε=0.05 k7 | 0.014 |
| ε=0.25 k7 | 0.217 |
| ε=0.5 k7 | 0.345 |
| ε=1.0 k7 | 0.591 |
| ε=1.5 k7 | 0.754 |
| ε=2.0 k7 | 0.849 |

The k=7 series shows monotonic convergence. The k=1 series also converges but saturates and reverses slightly at ε=2.0 (cos=0.460 vs 0.593 at ε=1.5) — stronger training with weak attacks at very high ε may reach a different local solution.

Cross-step agreement (cos between k=1 and k=7 at the same ε) also grows with ε: 0.32 at ε=0.05 → 0.74 at ε=1.5, suggesting that for moderate ε both attack variants converge to similar gradient directions.

See figure: [`figures/gradient_direction_convergence.png`](../figures/gradient_direction_convergence.png)

### 2.4 Per-class gradient directions

Projecting each model's per-class mean unit gradient into a shared PCA space shows:

- Std models: all 10 class gradients point near the population mean (small PCA deviation), confirming their gradients are not class-discriminative in direction
- Robust models (high ε, k=7): class gradients fan out distinctly, becoming more class-specific as ε grows

See figure: [`figures/gradient_geometry_perclass_gnorm_scaled.png`](../figures/gradient_geometry_perclass_gnorm_scaled.png)

---

## 3. First-Order Transfer Model

### 3.1 Transfer metric definition

For a source model A and target model B, the normalized gradient transfer at perturbation scale α is:

```
T(A→B, α) = E_x[ logit_B(x + α·ĝ_A) − logit_B(x) ]
```

where `ĝ_A = g_A / ‖g_A‖` is the unit-normalized gradient of A.

The normalized version controls for self-transfer scale:

```
T_norm(A→B, α) = T(A→B, α) / √( |T(A→A, α)| · |T(B→B, α)| )
```

### 3.2 First-order approximation

At small α the transfer is well-approximated by a linear (first-order) expansion:

```
T(A→B, α) ≈ α · ĝ_A · ∇_x logit_B(x)
           = α · ĝ_A · g_B
           = α · ‖g_B‖ · cos(ĝ_A, g_B)
```

Normalizing:

```
T_norm(A→B, α) ≈ √(‖g_B‖ / ‖g_A‖) · cos(A, B)
```

This first-order formula was validated at α=0.01:
- **Pearson r = 0.9947** between predicted and measured T_norm across all 19×19 pairs
- The formula fully explains the asymmetry: T_norm(A→B) ≠ T_norm(B→A) because ‖g_A‖ ≠ ‖g_B‖

### 3.3 Transfer asymmetry from gradient norm ratio

The gradient norm spans ~100×: std models have ‖g‖≈38, ε=2.5 k=7 has ‖g‖≈0.39. The ratio √(‖g_B‖/‖g_A‖) creates large directional asymmetry:

- **std → robust:** small transfer (std gradient is near-orthogonal to robust gradient, cos ≈ 0.006)
- **robust → std:** also small in absolute terms, but the norm ratio √(38/0.39)≈10× amplifies any nonzero cos

In practice T_norm(robust→std) can be substantially larger than T_norm(std→robust) even when cosine similarity is symmetric, purely from the norm ratio factor.

### 3.4 Breakdown at large α

The first-order model holds well at α ≤ 1.0 (r ≈ 0.99 at α=0.01, r ≈ 0.91 at α=1.0). At α=2.0, std model self-transfer T_norm(std→std) goes negative — indicating the loss landscape curves back and the perturbation overshoots the loss maximum. This is captured by diagonal entries in the heatmap becoming negative (shown as white/red in the transfer heatmap figures).

---

## 4. Summary

| Finding | Evidence |
|---|---|
| Gradient norms drop 100× with ε | gnorm: std≈38, ε=2.5k7≈0.39 |
| Std ↔ robust gradients are near-orthogonal | cos ≈ 0.006 |
| Robust model gradients converge with ε (k=7) | cos to ε=2.5k7 ref: 0.85 at ε=2.0 |
| Transfer asymmetry is explained by norm ratio | First-order r=0.9947 at α=0.01 |
| Gradient direction space is ~2D | Top-2 eigenvectors capture 48% variance |
| Within-class consistency grows with ε | Per-class PCA arrows fan out at high ε |

The overall picture: adversarial training drives the model toward a distinct "robustness attractor" in gradient direction space that is nearly orthogonal to the standard-training solution. The attractors for different ε levels form a smooth continuum, and gradient transfer between models is quantitatively explained by a simple first-order formula involving only gradient norms and cosine similarity.

---

## 5. Figures

| Figure | Description |
|---|---|
| [`gradient_geometry_mds_pca.png`](../figures/gradient_geometry_mds_pca.png) | MDS embedding (1−cos) and PCA arrow plot of all 19 model gradients |
| [`gradient_geometry_perclass_gnorm_scaled.png`](../figures/gradient_geometry_perclass_gnorm_scaled.png) | Per-class gradient arrows in PCA space, scaled by raw ‖g‖ |
| [`gradient_geometry_cosine_analysis.png`](../figures/gradient_geometry_cosine_analysis.png) | Cos-sim eigenspectrum and pairwise cos vs ε gap |
| [`gradient_direction_convergence.png`](../figures/gradient_direction_convergence.png) | Convergence toward high-ε attractor + MDS trajectory |
| [`gradient_transfer_heatmap_alpha*.png`](../figures/) | T_norm heatmaps at α ∈ {0.01, 0.1, 0.2, 0.5, 1.0, 2.0} |
| [`gradient_transfer_linear_model_alpha*.png`](../figures/) | First-order predicted T_norm vs measured |
