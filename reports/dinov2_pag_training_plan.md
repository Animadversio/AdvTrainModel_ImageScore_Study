# DINOv2 PAG Adversarial Fine-tuning Plan

**Date:** 2026-05-27
**Goal:** Produce Perceptually Aligned Gradients (PAG) in DINOv2 ViT-B/14 + reg4 via adversarial fine-tuning, analogous to CLIPAG for CLIP.
**Script:** `scripts/adv_finetune_dinov2_imagenet.py`
**Launcher:** `bash/adv_finetune_dinov2.sh`

---

## Motivation

CLIPAG (Gal et al., WACV 2024) showed that adversarially fine-tuning CLIP with a small threat model produces perceptually aligned input gradients — gradients w.r.t. the input image become semantically meaningful and visually interpretable. We apply the same principle to DINOv2, a purely visual SSL backbone, to study:

1. Whether PAG emerges in vision-only models under similar adversarial fine-tuning
2. Whether feature alignment loss (MSE on CLS token) or classification loss (CE on frozen head) is more effective for inducing PAG
3. How fine-tuning affects clean accuracy, adversarial robustness, and CLS token similarity to the original pretrained model

---

## Architecture

| Component | Details |
|-----------|---------|
| Student backbone | DINOv2 ViT-B/14 + 4 registers (86M params), fine-tuned |
| Teacher backbone | Same pretrained DINOv2, *frozen* (eval, no_grad) |
| Linear head | 4-layer linear probe: 3840→1000, *frozen* |
| Input | 4× CLS (blocks 9–12) concatenated + mean patch token = 3840-dim |

The teacher provides a stable feature target. The frozen head allows measuring classification accuracy throughout training without head drift.

---

## Training Objectives

Three objectives compared under identical hyperparameters:

| Run | Objective | Loss |
|-----|-----------|------|
| A | `feat-only` | MSE(CLS_adv, CLS_teacher) |
| B | `feat-at` | CE(adv) + λ · MSE(CLS_adv, CLS_teacher) |
| C | `ce-at` | CE(adv) only — standard AdvTrain baseline |

**feat-only** is the direct analog of CLIPAG's contrastive adversarial loss: the attack maximizes feature distance (MSE on CLS), and the model is trained to minimize it. No classification signal.

**feat-at** combines feature alignment with classification — expected to retain clean accuracy better while also producing PAG.

**ce-at** is the standard Madry adversarial training baseline, using only classification CE. Included to isolate the effect of the feature loss on PAG quality.

---

## Design Comparison: DINOv2-PAG vs CLIPAG

| Aspect | CLIPAG | DINOv2-PAG (ours) |
|--------|--------|-------------------|
| Base model | CLIP ViT-B/32 (88M) | DINOv2 ViT-B/14 (86M) |
| Attack norm | L2 | L2 |
| Attack ε | 1.5 | 1.5 |
| PGD steps (train) | 5 | 5 |
| PGD steps (eval) | 20 (L∞ 8/255 in ablation) | 20 |
| Learning rate | 2e-5 | 2e-5 |
| Weight decay | 1e-4 | 1e-4 |
| Optimizer | AdamW | AdamW |
| Effective batch | 40,960 (8× A40, grad accum ×10) | 64 (1× H100) |
| LR schedule | not reported | warmup 2K + cosine to 1e-7 |
| Total steps | not reported ("short finetuning") | 50,000 (pilot) |
| Frozen components | text encoder | teacher backbone + linear head |
| Finetuned | vision encoder | student backbone (LLRD) |
| Loss type | contrastive cosine similarity (in-batch negatives) | per-sample MSE on CLS token |
| Dataset | SBU + CC3M + CC12M + LAION-400M | ImageNet-1K (1.28M images) |
| LLRD | not reported | 0.75 per block |
| Training data pairs | image–text | image only |

**Key differences:**

- **Batch size**: CLIPAG needs large batch for contrastive in-batch negatives. Our MSE loss is per-sample, so batch=64 is sufficient.
- **Loss function**: CLIPAG maximizes contrastive similarity distance; we maximize per-sample CLS MSE. Functionally analogous but simpler.
- **Dataset**: We use ImageNet-1K (classification labels available) rather than web-scraped image-text pairs. This allows measuring classification accuracy throughout training.
- **Frozen head**: We evaluate classification with a frozen 4-layer probe, isolating backbone feature quality from head adaptation.
- **LLRD**: We apply layer-wise LR decay (factor=0.75) to preserve pretrained features in early layers while allowing late blocks to adapt.

---

## Hyperparameters

```
--eps          1.5        # L2 attack radius (CLIPAG value)
--pgd_steps    5          # PGD steps during training (CLIPAG value)
--peak_lr      2e-5       # peak learning rate (CLIPAG value)
--min_lr       1e-7       # cosine decay floor
--weight_decay 1e-4       # AdamW weight decay (CLIPAG value)
--llrd         0.75       # layer-wise LR decay per ViT block
--batch_size   64         # per-GPU (H100)
--warmup_steps 2000       # linear warmup
--total_steps  50000      # pilot run
--feat_lambda  1.0        # weight for MSE term in feat-at
```

**LR schedule**: linear warmup (0 → 2e-5 over 2K steps) then cosine decay (2e-5 → 1e-7 over 48K steps).

**Effective dataset passes**: 50K steps × 64 batch ≈ 3.2M image-steps ≈ 2.5 epochs over ImageNet-1K.

---

## Evaluation Metrics

Evaluated every 500 steps on 1000 val images (fast), and at each checkpoint (5K steps) on the same 1K subset:

| Metric | Description |
|--------|-------------|
| `eval/nat_acc` | Clean top-1 accuracy (frozen head, clean images) |
| `eval/adv_acc` | PGD-20 L2 ε=1.5 adversarial accuracy (frozen head) |
| `eval/cls_cos` | Mean cosine similarity: CLS_student vs CLS_teacher (clean images) |

`cls_cos` tracks feature drift from the pretrained backbone. PAG models are expected to show lower `cls_cos` (features changed) while retaining meaningful gradient structure.

---

## Expected Outcomes

- **feat-only**: lowest `cls_cos` (features change most to resist attack), potentially strongest PAG, lowest clean accuracy
- **feat-at**: balanced — retains classification accuracy while producing PAG
- **ce-at**: standard robustness, may produce PAG as a side-effect (known from unimodal literature), highest clean accuracy among adversarially trained models

PAG quality will be assessed visually via input gradient visualization after training (using `scripts/visualize_input_gradients.py` with `--norm signed_gray`).

---

## Output Paths

```
$STORE/DL_Projects/adv_train_image_score_study/
  dinov2_pag_feat-only_l2eps1p5_pgd5_50ksteps/
  dinov2_pag_feat-at_l2eps1p5_pgd5_50ksteps/
  dinov2_pag_ce-at_l2eps1p5_pgd5_50ksteps/
```

Each directory contains:
- `args.json` — all hyperparameters
- `checkpoint_{step:07d}.pt` — periodic checkpoints (every 5K steps, all kept)
- `checkpoint.latest.pt` — latest (for resume)
- `checkpoint.best.pt` — best adv_acc
- `tb/` — TensorBoard logs

---

## References

- Gal et al., "CLIPAG: Towards Generator-Free Text-to-Image Generation", WACV 2024. arXiv:2306.16805
- Engstrom et al., "Adversarial Robustness as a Prior for Learned Representations", 2019
- Madry et al., "Towards Deep Learning Models Resistant to Adversarial Attacks", ICLR 2018
- Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision", TMLR 2024
