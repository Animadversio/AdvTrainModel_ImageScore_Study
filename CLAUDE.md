# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# adv_train_image_score_study

Research repo studying **adversarial training and its relationship to image scoring / diffusion
scores**, on the Kempner (Harvard FASRC) cluster. Two model tracks run in parallel:

1. **CIFAR-10 ResNet18** — adversarial training from scratch and adversarial fine-tuning ablations.
2. **DINOv2 ViT-B/14 ImageNet** — adversarial fine-tuning to induce Perceptually Aligned
   Gradients (PAG), a CLIPAG analog.

The scientific through-line: input gradients of adversarially trained classifiers vs. the score
(and CFG direction) of EDM diffusion models — see `reports/cfg_guidance_gradient_alignment.md`.

## Environment & Paths

There is no build, lint, or test suite. The repo was migrated from the Kempner (Harvard FASRC)
cluster to the Janelia workstation in Dec 2026; all experiments and reports were produced on Kempner.

```bash
# Workstation python (2x RTX PRO 6000, no Slurm here)
~/envs/base/.venv/bin/python        # or the `rbase` alias
```

Path mapping from the Kempner era (shell vars are exported in `~/.bashrc`):

| Kempner | Here |
|---|---|
| `/n/holylfs06/LABS/kempner_fellow_binxuwang/Users/binxuwang` (`$STORE_DIR`) | `$hvd_store` = `/groups/binxuwang/binxuwanglab/Harvard_Transfer` |
| `/n/home12/binxuwang` | `$hvd_home` = `/groups/binxuwang/binxuwanglab/home_backup_20261201` |
| `/n/home12/binxuwang/Github` | `$hvd_github` = `$hvd_home/Github` |

`scripts/`, `notebooks/`, `bash/` and `$hvd_store/DL_Projects/adv_train_image_score_study/dinov2_pag_registry.json`
already use the new prefixes. `reports/*.md` and `bash/logs/` keep the old `/n/...` paths as a
historical record. The `bash/*.sh` launchers still carry Kempner `#SBATCH` directives and the
`torch2` conda activation, which do not exist here — run the python command inside them directly.

Every script hardcodes the same storage root near the top of the file rather than reading env vars:

```python
STORE_DIR = "/groups/binxuwang/binxuwanglab/Harvard_Transfer"            # == $hvd_store
DEFAULT_DATA = f"{STORE_DIR}/Datasets"                                        # CIFAR-10, ImageNet, EDM ckpts
DEFAULT_OUT  = f"{STORE_DIR}/DL_Projects/adv_train_image_score_study"         # all run outputs
```

When adding a script, copy that constant block; do not invent a new output location.

External repos on `sys.path` at runtime (not pip-installed as deps of this repo):
- `$hvd_github/robustness/` — MadryLab robustness lib (see its own CLAUDE.md)
- `$hvd_github/edm/` — NVIDIA EDM (`dnnlib`, `torch_utils`) for diffusion scores
- `$STORE_DIR/torch_cache/hub/facebookresearch_dinov2_main` — DINOv2 model code

## Running Experiments

Quick validation before submitting a long job — most training scripts have a fast path:

```bash
# CIFAR: 5 epochs, batch 64
python scripts/train_cifar10_adv_standalone.py --smoke-test
python scripts/finetune_adv_standalone.py --smoke-test --finetune-from <ckpt>

# DINOv2: 10-step dry run on 1 GPU
sbatch bash/dryrun_dinov2_pag.sh
```

Real runs go through Slurm:

```bash
sbatch bash/sweep_eps_adv.sh          # array 0-13: eps × attack-steps grid, CIFAR from scratch
sbatch bash/sweep_finetune_adv.sh     # freeze-mode ablation
sbatch bash/adv_finetune_dinov2.sh    # array 0-2: feat-only / feat-at / ce-at objectives
sbatch bash/eval_pgd_sweep.sh         # batch PGD eval of all CIFAR checkpoints → tables/*.csv
squeue -u $USER
```

The `sbatch` commands above are the Kempner launchers; on the workstation run the underlying
python command directly on a local GPU.

## Architecture

### Two implementations of the same CIFAR recipe

`scripts/train_cifar10_adv.py` is the original **robustness-library + cox** version. Everything
current uses `scripts/train_cifar10_adv_standalone.py` instead: pure PyTorch, no cox, CSV logging.
The standalone script is the reference implementation — its `ResNet18` (CIFAR-adapted: 3×3 stem,
stride 1, no maxpool), `NormalizedModel`, and `pgd_attack` are deliberately matched to the
robustness lib so checkpoints and numbers are comparable.

**Model definitions are duplicated by design, not by accident.** `finetune_adv_standalone.py`
copies `ResNet18`/`NormalizedModel` verbatim so each training script stays self-contained;
`eval_adv_pgd_sweep.py` and `visualize_input_gradients.py` instead load them out of the standalone
script at runtime via `importlib.util.spec_from_file_location`. If you change the architecture or
the PGD attack, change it in **all** copies or checkpoints stop loading.

`core/` is currently empty — nothing has been factored out yet. Prefer keeping new experiment code
self-contained in `scripts/` unless you are deliberately consolidating the duplication.

### Key conventions shared across scripts

- Normalization is **inside** the model (`NormalizedModel`), so attacks operate in `[0,1]` pixel
  space and `eps` is always in pixel units.
- PGD step size defaults to `2.5 * eps / attack_steps` whenever `--attack-lr` is unset.
- PGD uses `random_start` + `use_best` (returns the highest-loss iterate per sample).
- Attacks run with the model in `eval()` mode, restored to `train()` afterwards.
- Checkpoints: `checkpoint.pt.latest`, `checkpoint.pt.best` (best adv acc), plus
  `<epoch>_checkpoint.pt` when `--save-ckpt-iters > 0`. DINOv2 uses `checkpoint.latest.pt` /
  `checkpoint.best.pt` / `checkpoint_%07d.pt`.
- Every checkpoint stores `args` (`vars(args)`), which downstream eval scripts read back to
  recover eps/steps — keep saving it.

### Fine-tuning ablation (`finetune_adv_standalone.py`)

`FREEZE_MAP` drives the whole ablation: `none / early / late / early1 / early3 / bn / late_bn /
head / backbone / conv1only / layer1only`. Most modes list submodules to *freeze*; `bn`, `late_bn`,
and `head` are special-cased (freeze all, then selectively unfreeze). Adding a mode means adding a
`FREEZE_MAP` entry **and**, for invert-style modes, a branch in `apply_freeze`.

`--flip-attack` negates the PGD gradient — Cooperative Perturbation Training (CPT), which minimizes
loss instead of maximizing it, and tracks *min* loss in `use_best`. See
`reports/cpt_cooperative_perturbation.md`.

### DINOv2 PAG (`adv_finetune_dinov2_imagenet.py`)

Student (trainable DINOv2 ViT-B/14 + reg4) / frozen teacher (same weights) / frozen 4-layer linear
probe head (3840→1000). Features are `get_intermediate_layers(n=4, return_class_token=True)`:
4 CLS tokens concatenated with the last block's mean patch token.

Three `--objective` values: `ce-at` (CE on adv only), `feat-at` (CE + λ·MSE to teacher CLS),
`feat-only` (pure MSE to teacher CLS — the CLIPAG analog). The attack loss mirrors the training
loss for each objective. Optimizer is AdamW with layer-wise LR decay (`build_param_groups`,
`--llrd 0.75`; `--invert_llrd` flips which end gets peak LR), step-based warmup + cosine schedule.
Supports `torchrun` DDP; eval/checkpointing run on rank 0 only behind `barrier()`.

## Slurm Script Pattern

New batch scripts should follow the existing ones:

```bash
#SBATCH --partition=kempner_h100 --account=kempner_binxuwang_lab
#SBATCH --gres=gpu:1 --cpus-per-task=16 --mem=64G
#SBATCH --array=0-13
#SBATCH --output=/n/home12/.../bash/logs/%A_%a_<name>.log
#SBATCH --error=/n/home12/.../bash/logs/%A_%a_<name>.err
```

- Sweeps use `SLURM_ARRAY_TASK_ID` decomposed by integer div/mod into parameter arrays.
- Long CIFAR runs write to `/tmp/<job>_<task>` and `rsync` to `$STORE_DIR/DL_Projects/...` at the
  end (avoids hammering holylfs during training). DINOv2 runs write straight to storage.
- Floats in experiment names use `p` for the decimal point: `eps0.5` → `eps0p5`.
- Run names encode the full config, e.g. `cifar10_resnet18_adv_l2_eps0p5_steps7_seed0`,
  `cifar10_finetune_<mode>_adv_l2_eps0p5_steps7`, `dinov2_pag_<objective>_l2eps1p5_pgd5_50ksteps`.

## Analysis Workflow

Training → `notebooks/*.ipynb` for analysis → `figures/*.png` + `tables/*.csv` →
a writeup in `reports/*.md`.

`figures/` and `tables/` contents are gitignored by default (`figures/*.png`, `tables/*.csv`, …);
commit selected outputs with `git add -f` when they back a report. Reports are markdown with a
dated header linking the script, launcher, notebook, and figures that produced them — follow that
format for new ones.

## Related repo: Jacob Prince's `dinov2-robust`

A coauthor's parallel DINOv2 robustification (L∞ token distillation, FARE-style), cloned locally:
code at `~/code/dinov2-robust-code` (github.com/jacob-prince/dinov2-robust), 27 checkpoints + loss
logs at `~/code/dinov2-robust` (huggingface.co/jacob-prince/dinov2-robust). Its checkpoints are bare
`state_dict`s; ours store weights under the `student` key. Both load `strict=True` into
`dinov2_vitb14_reg`.
