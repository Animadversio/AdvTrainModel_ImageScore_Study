# Fine-tuning Ablation: Which Layers Need Adversarial Training?

**Date:** 2026-05-26
**Models:** 12 ResNet18 variants — clean pretrained init → adversarial fine-tuning with frozen/unfrozen layer combinations
**Setting:** L2 ε=0.5, k=7, 50 epochs, lr=0.01, step-LR ×0.1 at ep 20 and 40
**Script:** `scripts/finetune_adv_standalone.py`
**Figure:** `figures/finetune_layer_diagram.{png,pdf}`, `figures/finetune_ablation_barplot.png`
**Notebook:** `notebooks/finetune_layer_diagram.ipynb`

---

## Main Findings

**You can recover most adversarial robustness by fine-tuning only the early layers.**
Freezing layer4+linear (the last ~75% of parameters) and adversarially training only conv1→layer3 achieves **64.5% adv acc** — nearly identical to full fine-tuning (66.3%) while updating only 25% of parameters.

**BN affine parameters in frozen layers are surprisingly powerful.**
Unlocking just the BN γ/β in otherwise-frozen deep layers (`late+BN` vs `late`) lifts adv acc from 54.4% → 62.0% at essentially the same parameter budget (~6%), almost matching full fine-tuning.

**Robustness requires changes to early/mid representations, not just the classifier head.**
Training only layer3+layer4+linear (`early` mode, 94% params) gives only 48.9% adv acc — *worse* than training the early layers alone — confirming that the early feature representations must change for adversarial robustness.

---

## Results Table

| Mode | Layers trained | Params (%) | Adv acc | Nat acc |
|---|---|---|---|---|
| full ft | all | 100% | **66.3%** | 88.5% |
| backbone | all except linear | ~100% | 66.0% | 88.4% |
| early3 | conv1→layer3 | 24.8% | **64.5%** | 87.5% |
| late+BN | conv1→layer2 + BN affine everywhere | 6.1% | **62.0%** | 86.2% |
| scratch | all (no pretrained init) | 100% | 61.9% | 81.7% |
| late | conv1→layer2 | 6.0% | 54.4% | 77.5% |
| BN only | BN affine, all layers | 0.09% | 53.2% | 80.8% |
| early | layer3→linear (freeze early) | 94.0% | 48.9% | 84.0% |
| layer1 only | layer1 block only | 1.3% | 32.4% | 49.4% |
| early1 | conv1+bn1+layer1 | 1.3% | 31.5% | 43.9% |
| conv1 only | conv1+bn1 | 0.02% | 14.5% | 16.0% |
| head only | linear | 0.05% | 11.9% | 56.9% |

**Reference baselines:**
- Clean pretrained (std seed0): adv≈0%, nat=94.0%
- Adv trained from scratch 150ep (ε=0.5, k=7): adv=67.4%, nat=87.1%

---

## Key Comparisons

### early3 ≈ full ft (25% vs 100% params)
Freezing layer4+linear loses only 1.8% adv acc. Layer4 (75% of params) is largely redundant for acquiring robustness from a clean pretrained init — the early feature representations are what matters.

### late+BN beats late by 8% despite same parameter count
`late` (train conv1+layer1+layer2) gets 54.4%. Adding BN γ/β in frozen layer3/layer4 (`late+BN`) jumps to 62.0%. The BN normalization statistics in the deep layers critically gate the representational capacity of the network — allowing adversarial gradients to propagate effectively through the frozen feature extractor.

### BN only: 53% adv acc with 0.09% of parameters
Updating only BN affine params (γ/β) across all layers gives surprisingly strong robustness. This suggests batch normalization carries significant class-discriminative capacity independent of the convolutional weights.

### early (train late layers) < late (train early layers)
Training layer3+layer4+linear (94% of params) gives 48.9% adv acc, while training only conv1+layer1+layer2 (6% of params) gives 54.4%. More parameters ≠ more robustness. The bottleneck is in the early representations.

### Pretrained init helps across all modes
Scratch (61.9%) matches full ft (66.3%) only at 50 epochs; training from clean init enables early3 (25% params) to match scratch (100% params). The pretrained features in layer4 are still useful even when frozen.

---

## Layer Architecture Reference (ResNet18 CIFAR-10)

| Submodule | Params | % of total |
|---|---|---|
| conv1 + bn1 | 1,856 | 0.02% |
| layer1 | 147,968 | 1.32% |
| layer2 | 525,568 | 4.70% |
| layer3 | 2,099,712 | 18.79% |
| layer4 | 8,393,728 | 75.12% |
| linear | 5,130 | 0.05% |
| BN affine (all) | 9,600 | 0.086% |
| **Total** | **11,173,962** | 100% |

---

## Bug Notes

- **early3 bug (fixed):** Original `FREEZE_MAP['early3']` listed `['conv1','bn1','layer1','layer2','layer3']` — this *froze* the early layers instead of the intended late ones. Fixed to `['layer4','linear']`. The buggy run achieved only 24.2% adv acc (training layer4+linear only). Fixed run: 64.5%.
- **layer1only semantics:** This mode trains *only the layer1 block* (not conv1/bn1). For "train conv1+bn1+layer1", use `early1`.

---

## Freeze Mode Definitions

```python
FREEZE_MAP = {
    'none':       [],                                          # train all
    'backbone':   ['linear'],                                  # freeze only head
    'early3':     ['layer4', 'linear'],                       # train conv1→layer3
    'late_bn':    None,   # special: train conv1→layer2 + BN affine in all layers
    'late':       ['layer3', 'layer4', 'linear'],             # train conv1→layer2
    'bn':         None,   # special: train only BN affine everywhere
    'early':      ['conv1', 'bn1', 'layer1', 'layer2'],       # train layer3→linear
    'early1':     ['layer2', 'layer3', 'layer4', 'linear'],   # train conv1→layer1
    'layer1only': ['conv1', 'bn1', 'layer2', 'layer3', 'layer4', 'linear'],
    'conv1only':  ['layer1', 'layer2', 'layer3', 'layer4', 'linear'],
    'head':       None,   # special: train only linear
}
```

---

## SLURM Jobs

| Task | Mode | Exp name | Job ID |
|---|---|---|---|
| 0 | scratch | cifar10_finetune_scratch_adv_l2_eps0p5_steps7 | 16102725 |
| 1 | full ft | cifar10_finetune_full_adv_l2_eps0p5_steps7 | 16102796 |
| 2 | early | cifar10_finetune_early_adv_l2_eps0p5_steps7 | 16102821 |
| 3 | late | cifar10_finetune_late_adv_l2_eps0p5_steps7 | 16102868 |
| 4 | backbone | cifar10_finetune_backbone_adv_l2_eps0p5_steps7 | 16102898 |
| 5 | bn | cifar10_finetune_bn_adv_l2_eps0p5_steps7 | 16102913 |
| 6 | head | cifar10_finetune_head_adv_l2_eps0p5_steps7 | 16102499 |
| 7 | conv1only | cifar10_finetune_conv1only_adv_l2_eps0p5_steps7 | 16111440 |
| 8 | layer1only | cifar10_finetune_layer1only_adv_l2_eps0p5_steps7 | 16111236 |
| 9 | early3 (fixed) | cifar10_finetune_early3_adv_l2_eps0p5_steps7 | 16152880 |
| 10 | late_bn | cifar10_finetune_late_bn_adv_l2_eps0p5_steps7 | 16146232 |
| 11 | early1 | cifar10_finetune_early1_adv_l2_eps0p5_steps7 | 16155079 |

All checkpoints at: `/n/holylfs06/LABS/kempner_fellow_binxuwang/Users/binxuwang/DL_Projects/adv_train_image_score_study/`
