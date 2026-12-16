# Cooperative Perturbation Training (CPT): Flipping the Attack Sign

**Date:** 2026-05-29
**Models:** ResNet18 on CIFAR-10 — clean pretrained init → 50 epochs fine-tuning (3 variants)
**Setting:** L2 ε=0.5, k=7, 50 epochs, lr=0.01, step-LR ×0.1 at ep 20 and 40
**Script:** `scripts/finetune_adv_standalone.py` with `--flip-attack` flag
**Figures:** `figures/cifar_cpt_summary.png`, `figures/cifar_cpt_at_traj.png`, `figures/grad_cifar_cpt_comparison.png`, `figures/grad_cifar_cpt_sim_heatmap.png`
**Notebook:** `notebooks/cpt_analysis.ipynb`

---

## Motivation

Standard adversarial training (AT) finds perturbations that *hurt* the model (maximizing loss) and trains on these hard examples. What happens if we flip the sign — finding perturbations that *help* the model (minimizing loss) instead?

**Standard AT (PGD):**
```
δ ← δ + α · ∇_δ L(f(x+δ), y)     # gradient ascent on loss
```

**Cooperative Perturbation Training (CPT):**
```
δ ← δ - α · ∇_δ L(f(x+δ), y)     # gradient descent on loss
```

The CPT perturbation moves the input in the direction of the input gradient — toward the model's "preferred" direction for the correct class. These are the same `x + α·ĝ` images explored in gradient perturbation sweeps: the model is maximally confident about the correct class on these inputs.

**Three hypotheses going in:**
1. *Collapse*: training on easy examples gives no challenge → near-zero adv acc
2. *Semantic amplification*: moving toward the gradient direction sharpens class features → different inductive bias
3. *Self-distillation*: trivially low loss → no learning signal → model barely changes

---

## Experimental Setup

Three runs from the same clean pretrained ResNet18 (seed 0):

| Variant | Attack | nat acc (final) | adv acc (best ckpt) |
|---------|--------|-----------------|---------------------|
| clean ft | none | 93.8% | ~0% |
| AT (standard) | PGD, maximize loss | 89.4% | **67.8%** |
| CPT (flip) | PGD, minimize loss | **83.0%** | **1.9%** |

**Reference:** std pretrained (no fine-tuning): nat=94.0%, adv≈0%

---

## Main Findings

### 1. CPT gains zero robustness

CPT adv acc stays at ~0.8–1.9% throughout training — no meaningful robustness is acquired. The hypothesis of collapse is confirmed: training on inputs the model is already maximally confident about provides no adversarial challenge.

### 2. CPT slightly hurts natural accuracy

CPT nat acc (83%) is worse than clean fine-tuning (93.8%) and the pretrained baseline (94%). Training on overconfident, "easy" examples appears to slightly overfit to a fragile manifold that reduces generalization on normal val images.

### 3. Gradient norms: CPT is intermediate

| Model | Gradient L2 norm |
|-------|-----------------|
| std pretrained | 35.5 |
| clean ft | 35.6 |
| CPT (flip) | **17.9** |
| AT (standard) | 3.3 |

CPT reduces gradient magnitude ~2× (vs 11× for AT). The model is changing, but not in the direction that creates small, structured gradients.

### 4. Gradient similarity: CPT develops weak class structure

Pairwise cosine similarity of gradients across 500 images (50/class × 10 classes):

| Model | Within-class | Between-class | Ratio |
|-------|-------------|---------------|-------|
| std pretrained | 0.00018 | 0.00010 | +1.9× |
| CPT (flip) | 0.00065 | −0.00005 | −13.9× |
| AT (standard) | 0.01353 | −0.00089 | −15.2× |

CPT develops a negative between-class correlation (like AT) and slightly elevated within-class correlation — but the absolute magnitudes are ~20× weaker than AT. Some class-specific gradient structure emerges, but it is very weak.

The heatmap shows CPT has faint block structure along the diagonal (within-class), confirming this. AT shows strongly visible class blocks.

### 5. AT develops repulsive cross-class gradients

Both AT and CPT show *negative* between-class cosine similarity. This means gradients for different classes are anti-correlated — the model has learned to push different classes apart in input gradient space. CPT achieves the same sign but tiny magnitude, suggesting this is a weak byproduct of any training on perturbed inputs.

---

## Interpretation

CPT creates a self-reinforcing loop: the perturbation moves the input toward whatever the model currently believes is "most class-like," and training on these examples reinforces existing (fragile) features without building new robust ones. The model never encounters inputs that challenge its current decision boundary.

In contrast, standard AT forces the model to correctly classify inputs near the decision boundary, requiring robust features that generalize across the ε-ball. CPT does the opposite: it trains on inputs near the "center" of the class manifold (as seen by the model), which overfits the model's existing fragile high-frequency features.

**Analogy:** AT is like training on hard exam questions; CPT is like training only on questions you already know the answer to with high confidence.

---

## Connection to Gradient Visualization

The input gradient of CPT-trained model (grad viz figure) shows:
- Less noisy than std pretrained (some smoothing occurred)
- No clear class-specific patterns (unlike AT which shows structured, class-relevant features)
- Consistent with intermediate gradient norm and weak within-class similarity

The CPT perturbation direction (x + α·ĝ) was previously visualized in the gradient perturbation sweep — those images show class-semantic content sharpen as α increases. But training on these does not teach the model to be robust; it reinforces the same direction.

---

## Implementation Note

One-line change in `pgd_attack()` in `finetune_adv_standalone.py`:
```python
# Standard AT:
x_adv = x_adv + step_size * grad / (g_norm + 1e-10)

# CPT (flip):
x_adv = x_adv - step_size * grad / (g_norm + 1e-10)   # --flip-attack flag
```

L2 projection and clipping remain identical; only the gradient direction is negated.
