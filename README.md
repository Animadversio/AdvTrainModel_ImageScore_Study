# adv_train_image_score_study

Experimental study of adversarial training and image scoring, building on the MadryLab robustness library.

## Repository Structure

```
adv_train_image_score_study/
├── scripts/     # Experiment scripts: training, evaluation, analysis, CLI tools
├── core/        # Reusable functions and library code
├── bash/        # Slurm batch scripts for cluster job submission
├── figures/     # Summary figures and plots
├── tables/      # Summary tables (CSV, LaTeX, etc.)
└── notebooks/   # Jupyter notebooks for exploration and visualization
```

## Setup

```bash
# Install the robustness library (from local clone)
pip install -e /groups/binxuwang/binxuwanglab/home_backup_20261201/Github/robustness

# Or install from PyPI
pip install robustness
```

## Key References

- MadryLab/robustness: `/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/robustness/` (see CLAUDE.md there)
- HuggingFace pretrained models: `madrylab/robust-imagenet-models`
- Madry et al. 2018: "Towards Deep Learning Models Resistant to Adversarial Attacks"
