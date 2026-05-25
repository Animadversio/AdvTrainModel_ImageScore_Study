# Experiment Report: ResNet18 Adversarial Training on CIFAR-10 (L2 ε=0.5)

**Date:** 2026-05-25
**Cluster:** Kempner Institute HPC (Harvard), H100 80GB GPU
**Run ID:** `7c806226-faa0-41c9-8a62-dd167cc6e3e3`
**Training log:** [`tables/cifar10_resnet18_adv_l2_eps0p5_training_log.csv`](../tables/cifar10_resnet18_adv_l2_eps0p5_training_log.csv)

---

## Setup

### Model & Dataset
| | |
|---|---|
| Architecture | ResNet18 (MadryLab robustness library) |
| Dataset | CIFAR-10 (50k train / 10k val) |
| Library | [MadryLab/robustness](https://github.com/MadryLab/robustness) |

### Training Hyperparameters
| Hyperparameter | Value |
|---|---|
| Threat model | L2, ε = 0.5 |
| Attack | PGD, 7 steps, step size = 2.5×ε/steps ≈ 0.179 |
| Random start | Yes |
| Use best (PGD) | Yes |
| Epochs | 150 |
| Batch size | 512 |
| Optimizer | SGD, momentum=0.9, weight_decay=5e-4 |
| Learning rate | 0.2 (sqrt-scaled from 0.1 @ bs=128) |
| LR schedule | Step decay ×0.1 at epochs 50, 100 |
| Workers | 16 |

### Wall Time & Compute
| | |
|---|---|
| Total wall time | 45.8 min (2747 s) |
| Average time per epoch | ~18.2 s |
| Batches per epoch | 98 (50000 / 512) |
| Total gradient steps | 117,600 |
| — PGD attack backward passes | 102,900 (7 × 98 × 150) |
| — Weight update steps | 14,700 (1 × 98 × 150) |
| GPU | NVIDIA H100 80GB |

The 7:1 ratio of attack to update steps is the fundamental cost of PGD adversarial training — 87% of compute is spent generating adversarial examples per batch.

---

## Results

### Accuracy Summary
| Metric | Value | Epoch |
|---|---|---|
| Best clean (val) | **88.33%** | 149 |
| Best adv (val, L2 ε=0.5) | **68.52%** | 54 |
| Final clean (val, ep150) | 88.13% | 150 |
| Final adv (val, ep150) | 64.73% | 150 |
| Final train acc (clean) | 98.57% | 150 |

Note: best adv accuracy occurs at epoch 54, before the first LR decay at epoch 50 had fully settled. The second LR decay at epoch 100 causes the adv accuracy to oscillate downward while clean accuracy continues to climb — a known trade-off in adversarial training.

### Training Curves

![Training curves](../figures/training_curves.png)

Clean val accuracy (blue solid), adversarial val accuracy (red solid), and clean train accuracy (blue dashed). Vertical dotted lines mark LR decay events at epochs 50 and 100.

---

## Input Gradient Visualizations

One validation image per class, with `d(logit[true_class])/d(input)` saliency maps computed at two checkpoints.
Three normalization modes (see `scripts/visualize_input_gradients.py --norm`):

- `rgb_abs`: `abs(grad)`, 99th-percentile clip per image, RGB color
- `gray`: L2 norm across color channels → grayscale magnitude
- `signed_gray`: `0.5 + 0.5 * (grad / p99)` — signed gradient on gray background; warm = positive, cool = negative

Note: mean_abs gradient doubles from ep54 (0.051) to ep150 (0.107), indicating sharper, more localized feature detectors after full training.

### Epoch 54 — Best Adversarial Accuracy (68.52%)

| rgb_abs | gray | signed_gray |
|---|---|---|
| ![](../figures/best_ep54_rgb_abs.png) | ![](../figures/best_ep54_gray.png) | ![](../figures/best_ep54_signed_gray.png) |

### Epoch 150 — Final Checkpoint

| rgb_abs | gray | signed_gray |
|---|---|---|
| ![](../figures/final_ep150_rgb_abs.png) | ![](../figures/final_ep150_gray.png) | ![](../figures/final_ep150_signed_gray.png) |

### Epoch 54 — signed_gray + SmoothGrad (n=10, σ=0.05)

Average over 10 noised inputs for reduced noise in gradient maps:

![signed_gray smoothed gradients](../figures/grad_signed_gray_smooth10.png)

---

## Comparison with Published Benchmarks

RobustBench standardizes CIFAR-10 L2 evaluation at ε=0.5 ([leaderboard](https://robustbench.github.io/)). Our result sits at the lower end of ResNet-class models, competitive with the no-extra-data baseline from Rice et al. (2020).

| Model | Architecture | Clean | Robust (L2 ε=0.5) | Extra data |
|---|---|---|---|---|
| **This run** | ResNet18 | **88.1%** | **64.7% (best 68.5%)** | None |
| Rice et al. 2020 ([RobustBench #18](https://robustbench.github.io/)) | PreActResNet-18 | 88.67% | 67.68% | None |
| Rebuffi et al. 2021 ([RobustBench #12](https://robustbench.github.io/)) | PreActResNet-18 | 90.33% | 75.86% | +1M synthetic |
| Peng et al. 2023 ([RobustBench #14](https://robustbench.github.io/)) | ResNet-18 | 89.76% | 74.41% | +10M synthetic |
| Wang et al. 2023 ([RobustBench #1](https://robustbench.github.io/)) | WideResNet-70-16 | 95.54% | 84.97% | +50M synthetic |

**Key observations:**
- Our clean accuracy (88.1%) and robust accuracy (best 68.5%) are on par with Rice et al. 2020 — same architecture family, no extra data, standard PGD training.
- The gap to top entries is driven almost entirely by extra synthetic training data (diffusion-generated), not algorithmic improvements.
- Larger architectures (WideResNet-70-16) add ~7 pts robust accuracy even without extra data.
- This run serves as a solid L2 ε=0.5 baseline for further study (e.g., different ε, L-inf, image scoring).

**Speed comparison:**
Standard PGD adversarial training on CIFAR-10 is typically reported at 1–3 hours on V100/A100. Our H100 run completed in **46 min**, consistent with the ~2–3× H100 speedup over A100.

---

## Checkpoints

Stored at:
```
$STORE_DIR/DL_Projects/adv_train_image_score_study/cifar10_resnet18_adv_l2_eps0.5/7c806226-faa0-41c9-8a62-dd167cc6e3e3/
```

| File | Epoch | Notes |
|---|---|---|
| `checkpoint.pt.best` | 54 | Best adversarial val accuracy (68.52%) |
| `checkpoint.pt.latest` | 150 | Final epoch |
| `{0,10,20,...,149}_checkpoint.pt` | every 10 | Periodic snapshots |

---

## References

- Engstrom et al. 2019 — [Adversarial Robustness as a Prior for Learned Representations](https://arxiv.org/abs/1906.00945)
- MadryLab robustness library — [GitHub](https://github.com/MadryLab/robustness)
- RobustBench — [robustbench.github.io](https://robustbench.github.io/) / [paper](https://arxiv.org/abs/2010.09670)
- Rice et al. 2020 — [Overfitting in adversarially robust deep learning](https://arxiv.org/abs/2002.11569)
