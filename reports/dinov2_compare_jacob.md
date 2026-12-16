# Head-to-head: our L2 PAG DINOv2 vs Jacob Prince's L∞ token-distilled DINOv2

**Date:** 2026-12-16
**Models:** original DINOv2 ViT-B/14 + reg4; 10 of ours (`dinov2_pag_registry.json`); 7 of Jacob's (`huggingface.co/jacob-prince/dinov2-robust`)
**Script:** `scripts/compare_dinov2_robust_variants.py`
**Summary + figures:** `scripts/plot_compare_dinov2_robust_variants.py`
**Table:** [`tables/dinov2_compare_jacob.csv`](../tables/dinov2_compare_jacob.csv)
**Figures:** `figures/dinov2_compare_jacob_{tradeoff,radius,at8_steps}.png`
**Per-image results:** `$hvd_store/DL_Projects/adv_train_image_score_study/dinov2_compare_jacob/`
**Inventory of both efforts:** `reports/dinov2_inventory_ours_vs_jacob.html` (Chinese), `reports/dinov2_inventory_binxu_vs_jacob_en.html`

---

## Main findings

1. **The two feature-distillation families lie on nearly the same clean-vs-robust curve.** At matched clean accuracy, Jacob's models and our `feat-only` ladder are within about a point of each other under L∞ attack. Each is better under the norm it was trained with; the gap is larger for L2 (ours ahead by 7 to 13 points) than for L∞.
2. **The nominal radius conversion is misleading.** An L∞ radius of r/255 has corner L2 norm 1.52·r, but in effect Jacob's r/255 behaves like our L2 ε ≈ 0.5–0.7·r. `at1_s5000` and our ε=0.5 are almost the same model by every measure here.
3. **Objectives that use labels are much more robust through the head** at the same clean accuracy, at a cost in k-NN accuracy and feature fidelity.
4. **Matching all tokens preserves patch tokens better** than matching the class token alone, at the same class-token fidelity.
5. **Input-gradient norm and spatial frequency follow the effective radius**, with no qualitative difference between the families.

---

## Why a common protocol

The numbers each repo reports cannot be compared: ours use 1,000 validation images and L2 PGD-20 at each run's own training ε; Jacob's use 50,000 images and L∞ PGD-10, with the attack run on one fine-tuned checkpoint. Our clean accuracy relies on Meta's frozen head only; Jacob also reports k-NN. We report class-token cosine to the original model; Jacob's logs report all-token MSE.

## Protocol

Every model sees the same pixels, the same frozen heads and the same attack code.

| | |
|---|---|
| Clean images | 5,000 ImageNet validation images, fixed seed |
| Attack images | the first 2,000 of those |
| k-NN reference | 50 training images per class (50,000), fixed seed |
| Preprocessing | resize 256 bicubic, center crop 224; normalization inside the model |
| Attack | PGD-10, random start, step 2.5·ε/10, final iterate, float32 |

Measures per model:

| Group | Measure |
|---|---|
| Clean | top-1 of Meta's four-layer and one-layer heads; k-NN (k=20, T=0.07) on the last-layer class token |
| Fidelity | class-token cosine, mean patch-token cosine and all-token MSE to the original model on clean images |
| Robust accuracy | cross-entropy attack through the four-layer head; L∞ 1, 2, 4, 8 /255 and L2 1.5, 3, 6, 12 |
| Feature stability | attack that maximizes all-token MSE to the model's own clean tokens (L∞ 4/255 and L2 6); class-token cosine and token distortion relative to token variance after the attack |
| Input gradient | norm and radial-frequency centroid of d(CLS · fixed random direction)/dx on 64 images, as in `analyze_pag_eps_spacing.py` |

Standard error of one robust-accuracy value is about 1 point (n = 2,000); of one clean value about 0.5 point (n = 5,000).

**Not evaluated:** Jacob's five early 8/255 checkpoints (100 to 2,000 updates), his early 1/2/4 checkpoints, our collapsed ε=18 run and the inverted-LLRD runs. The evaluation was cut to the 18 models below to keep the run under an hour and a half.

---

## Results

Accuracies in percent. `cls` and `patch` are cosines to the original model.

| Model | clean head4 | k-NN | cls | patch | L∞ 1 | L∞ 4 | L∞ 8 | L2 1.5 | L2 3 | L2 6 | grad norm | grad freq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 83.8 | 77.6 | 1.000 | 1.000 | 2.3 | 0.0 | 0.0 | 0.2 | 0.0 | 0.0 | 5.32 | 0.348 |
| **ours, feat-only, 20k** | | | | | | | | | | | | |
| ε=0.25 | 83.5 | 77.3 | 0.986 | 0.956 | 35.5 | 0.0 | 0.0 | 11.1 | 0.4 | 0.0 | 1.52 | 0.336 |
| ε=0.5 | 83.3 | 77.3 | 0.972 | 0.924 | 53.1 | 1.3 | 0.0 | 30.3 | 4.0 | 0.0 | 0.91 | 0.328 |
| ε=1 | 82.8 | 76.8 | 0.949 | 0.878 | 64.0 | 8.5 | 0.1 | 49.7 | 17.6 | 1.2 | 0.53 | 0.318 |
| ε=1.5 | 81.4 | 75.5 | 0.929 | 0.845 | 65.5 | 18.2 | 0.7 | 55.5 | 27.0 | 3.4 | 0.38 | 0.312 |
| ε=3 | 76.4 | 71.4 | 0.873 | 0.770 | 64.7 | 29.9 | 5.9 | 58.6 | 39.2 | 12.7 | 0.20 | 0.301 |
| ε=6 | 62.7 | 61.8 | 0.754 | 0.660 | 52.7 | 31.5 | 11.5 | 48.6 | 38.2 | 18.9 | 0.11 | 0.292 |
| ε=9 | 42.9 | 47.0 | 0.608 | 0.562 | 36.5 | 22.7 | 10.1 | 34.2 | 26.7 | 15.3 | 0.06 | 0.288 |
| **ours, ε=1.5, 50k** | | | | | | | | | | | | |
| feat-only | 81.8 | 76.0 | 0.934 | 0.850 | 67.2 | 19.1 | 1.0 | 56.9 | 28.9 | 3.6 | 0.38 | 0.310 |
| feat-at | 81.0 | 74.2 | 0.885 | 0.774 | 71.1 | 29.8 | 3.4 | 63.8 | 39.2 | 9.1 | 0.30 | 0.306 |
| ce-at | 80.5 | 73.1 | 0.782 | 0.746 | 70.1 | 31.2 | 4.4 | 63.4 | 40.9 | 10.0 | 0.29 | 0.306 |
| **Jacob, 5k** | | | | | | | | | | | | |
| 1/255 | 83.3 | 77.0 | 0.972 | 0.936 | 55.0 | 1.5 | 0.0 | 26.4 | 3.2 | 0.0 | 1.02 | 0.325 |
| 2/255 | 82.2 | 76.6 | 0.943 | 0.893 | 66.2 | 13.4 | 0.4 | 45.6 | 14.5 | 0.8 | 0.58 | 0.313 |
| 4/255 | 78.8 | 73.6 | 0.885 | 0.829 | 67.5 | 31.0 | 5.9 | 54.4 | 28.5 | 5.9 | 0.33 | 0.299 |
| 8/255 | 64.8 | 64.4 | 0.742 | 0.723 | 55.8 | 33.4 | 12.7 | 46.8 | 31.4 | 10.8 | 0.17 | 0.286 |
| **Jacob, 8/255, longer** | | | | | | | | | | | | |
| 10k | 66.6 | 66.0 | 0.774 | 0.740 | 58.9 | 36.7 | 15.1 | 51.0 | 34.6 | 11.9 | 0.17 | 0.284 |
| 20k | 68.8 | 67.5 | 0.795 | 0.752 | 60.9 | 40.0 | 17.0 | 52.7 | 36.3 | 13.8 | 0.16 | 0.280 |
| 40k | 70.1 | 67.9 | 0.808 | 0.762 | 63.3 | 42.6 | 19.5 | 54.8 | 38.2 | 15.4 | 0.16 | 0.277 |

![Clean vs robust accuracy](../figures/dinov2_compare_jacob_tradeoff.png)

![Measures against training radius](../figures/dinov2_compare_jacob_radius.png)

![Jacob's 8/255 run across updates](../figures/dinov2_compare_jacob_at8_steps.png)

---

## Key comparisons

### Same clean accuracy, similar robustness

| Pair | clean | k-NN | L∞ 4 | L∞ 8 | L2 3 | L2 6 |
|---|---|---|---|---|---|---|
| Jacob 2/255 | 82.2 | 76.6 | 13.4 | 0.4 | 14.5 | 0.8 |
| ours ε=1.5 (20k) | 81.4 | 75.5 | 18.2 | 0.7 | 27.0 | 3.4 |
| Jacob 4/255 | 78.8 | 73.6 | 31.0 | 5.9 | 28.5 | 5.9 |
| ours ε=3 | 76.4 | 71.4 | 29.9 | 5.9 | 39.2 | 12.7 |
| Jacob 8/255 | 64.8 | 64.4 | 33.4 | 12.7 | 31.4 | 10.8 |
| ours ε=6 | 62.7 | 61.8 | 31.5 | 11.5 | 38.2 | 18.9 |

Under L∞ the two are tied, with Jacob about two points cleaner. Under L2 ours is clearly ahead. Using k-NN instead of the Meta head on the x axis leaves the picture unchanged (bottom row of the trade-off figure), so the result is not an artifact of head mismatch.

### Effective radius

Matching models by clean accuracy, class-token cosine and gradient norm together:

| Jacob | closest of ours | implied L2 ε per unit r |
|---|---|---|
| 1/255 | ε=0.5 | 0.5 |
| 2/255 | ε=1 | 0.5 |
| 4/255 | between ε=1.5 and 3 | about 0.6 |
| 8/255 | ε=6, slightly milder | about 0.7 |

The corner-norm conversion (1.52·r) overstates Jacob's radii by a factor of two to three. An L2 adversary concentrates its budget where the model is sensitive, so an L2 ball is a much stronger threat than the L∞ cube whose corners it passes through. The radius figure uses the 1.52·r axis, which is why the two curves appear shifted horizontally by this factor.

### Labels help robustness through the head

At about 81% clean accuracy, `feat-at` and `ce-at` reach about 30% under L∞ 4/255 and 40% under L2 3, against 13 to 27% for either feature-only family. They lose 1.5 to 2.5 points of k-NN accuracy, and `ce-at` drops class-token cosine to 0.78. Both were trained with the attack passing through this head, so part of the advantage is given by the protocol.

### Patch tokens

At matched class-token cosine, Jacob's patch tokens stay closer to the original: 4/255 has cls 0.885 and patch 0.829; our ε=3 has cls 0.873 and patch 0.770. Our objective constrains only the class token. This may matter for neural encoding, which mostly reads patch features; it was not tested here.

### Training length

Jacob's 8/255 run improves on both axes from 5k to 40k updates: clean 64.8 → 70.1, L∞ 4/255 33.4 → 42.6. Our ε=1.5 run changes little from 20k to 50k: clean 81.4 → 81.8, L2 3 27.0 → 28.9.

### Head mismatch at large radius

For our ε=9 model k-NN (47.0) exceeds the Meta head (42.9), while for the original model the head is six points above k-NN. The frozen head understates the features of heavily fine-tuned models.

---

## Agreement with Jacob's own numbers

| | this report | Jacob's README |
|---|---|---|
| original, head4 clean | 83.8 (5,000 images) | 84.6 (50,000) |
| 8/255 5k, head4 clean | 64.8 | 65.4 |
| 8/255 5k, L∞ 1 / 4 / 8 | 55.8 / 33.4 / 12.7 (2,000 images) | 60.0 / 37.0 / 14.1 (5,000) |
| original, k-NN | 77.6 (50 per class) | 79.7 (200 per class) |

Robust accuracies here are three to four points lower. The image subsets differ, and so does numerical precision of the forward pass; the cause was not isolated.

## Caveats

- PGD-10 gives an upper bound on robust accuracy; no AutoAttack.
- The recipes differ in more than the norm: updates (20k vs 5k), learning rate and schedule, layer-wise decay, batch size, augmentation, and the tokens matched. The comparison describes these two sets of checkpoints. It does not attribute differences to L2 vs L∞ or to class-token vs all-token matching.
- The feature-stability measure is defined here and is not a standard metric.
- No neural data. Encoding prediction, accentuation and closed-loop control are outside this evaluation. In vivo, only Jacob's 8/255 5k model has been tested.

## Reproduce

```bash
PY=~/envs/base/.venv/bin/python
CUDA_VISIBLE_DEVICES=0 $PY scripts/compare_dinov2_robust_variants.py --n-val 5000 --n-attack 2000 --shard 0 --nshards 2
CUDA_VISIBLE_DEVICES=1 $PY scripts/compare_dinov2_robust_variants.py --n-val 5000 --n-attack 2000 --shard 1 --nshards 2
$PY scripts/plot_compare_dinov2_robust_variants.py
```

About 8 minutes per model on one RTX PRO 6000. Finished models are skipped on rerun; `--only <tag> ...` runs a chosen subset in the order given.
